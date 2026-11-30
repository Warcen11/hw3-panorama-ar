# -*- coding: utf-8 -*-
"""Optional experimental cylindrical panorama for wide-angle real-world photos.
Not used by the required planar panorama implementation or by unit tests.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Не удалось прочитать изображение: ' + str(path))
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError('Ошибка кодирования: ' + str(path))
    encoded.tofile(path)


def normalize_points(points):
    """Нормализация Хартли: центроид 0, среднее расстояние sqrt(2)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0 or not np.isfinite(points).all():
        raise ValueError("Некорректные точки")

    center = points.mean(axis=0)
    distances = np.linalg.norm(points - center, axis=1)
    mean_distance = distances.mean()
    if mean_distance < 1e-12:
        raise ValueError("Совпадающие точки")

    scale = np.sqrt(2.0) / mean_distance
    T = np.array([[scale, 0, -scale * center[0]],
                  [0, scale, -scale * center[1]],
                  [0, 0, 1]], dtype=np.float64)
    normalized = (points - center) * scale
    return normalized, T


def dlt(src, dst):
    """Нормализованный DLT; H отображает src в dst, H[2,2]=1."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) != len(dst) or len(src) < 4:
        raise ValueError("Нужно минимум четыре пары точек")

    src_n, T_src = normalize_points(src)
    dst_n, T_dst = normalize_points(dst)
    x, y = src_n[:, 0], src_n[:, 1]
    u, v = dst_n[:, 0], dst_n[:, 1]
    A = np.zeros((2 * len(src), 9), dtype=np.float64)
    A[0::2, 0:3] = np.column_stack([-x, -y, -np.ones(len(src))])
    A[0::2, 6:9] = np.column_stack([u*x, u*y, u])
    A[1::2, 3:6] = np.column_stack([-x, -y, -np.ones(len(src))])
    A[1::2, 6:9] = np.column_stack([v*x, v*y, v])

    _, singular_values, Vt = np.linalg.svd(A, full_matrices=True)
    if np.linalg.matrix_rank(A) < 8:
        raise ValueError("Вырожденная конфигурация точек")

    H_normalized = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ H_normalized @ T_src
    if not np.isfinite(H).all() or abs(H[2, 2]) < 1e-12:
        raise ValueError("Невозможно нормировать гомографию")
    return H / H[2, 2]


def project(points, H):
    points = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.column_stack([points, np.ones(len(points))]) @ np.asarray(H).T
    valid = np.abs(q[:, 2]) > 1e-12
    out = np.full((len(points), 2), np.inf)
    out[valid] = q[valid, :2] / q[valid, 2:3]
    return out


def ransac_homography(src, dst, threshold=3.0, iterations=500, seed=0):
    """Свой цикл RANSAC, свой DLT, маска инлаеров в исходном порядке."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) != len(dst) or len(src) < 4 or not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("Нужно минимум четыре корректные пары точек")
    if threshold <= 0 or iterations < 1:
        raise ValueError("Порог и число итераций должны быть положительными")

    rng = np.random.default_rng(seed)
    best_mask = None
    best_count = 0
    best_error = np.inf
    for _ in range(iterations):
        indices = rng.choice(len(src), size=4, replace=False)
        try:
            candidate = dlt(src[indices], dst[indices])
        except (ValueError, np.linalg.LinAlgError):
            continue
        errors = np.linalg.norm(project(src, candidate) - dst, axis=1)
        mask = np.isfinite(errors) & (errors < threshold)
        count = int(mask.sum())
        mean_error = float(errors[mask].mean()) if count else np.inf
        if count > best_count or (count == best_count and mean_error < best_error):
            best_mask, best_count, best_error = mask, count, mean_error

    if best_mask is None or best_count < 4:
        raise ValueError("RANSAC не смог найти гомографию")

    # Повторно оцениваем H по всем инлаерам, затем обновляем их маску.
    mask = best_mask
    for _ in range(3):
        H = dlt(src[mask], dst[mask])
        errors = np.linalg.norm(project(src, H) - dst, axis=1)
        updated = np.isfinite(errors) & (errors < threshold)
        if updated.sum() < 4:
            break
        if np.array_equal(updated, mask):
            break
        mask = updated
    H = dlt(src[mask], dst[mask])
    return H, mask


def match_points(image1, image2, detector='sift', ratio=0.75):
    """SIFT/ORB и ratio test; вернуть две согласованные Nx2 матрицы."""
    if detector == 'sift':
        feature = cv2.SIFT_create()
        norm = cv2.NORM_L2
    elif detector == 'orb':
        feature = cv2.ORB_create(nfeatures=3000)
        norm = cv2.NORM_HAMMING
    else:
        raise ValueError("Детектор должен быть sift или orb")

    def gray(image):
        if image.ndim == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    kp1, des1 = feature.detectAndCompute(gray(image1), None)
    kp2, des2 = feature.detectAndCompute(gray(image2), None)
    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        raise ValueError("Недостаточно признаков для сопоставления")

    matcher = cv2.BFMatcher(norm)
    candidates = matcher.knnMatch(des1, des2, k=2)
    good = [pair[0] for pair in candidates if len(pair) == 2 and
            pair[0].distance < ratio * pair[1].distance]
    if len(good) < 4:
        raise ValueError("Недостаточно хороших соответствий")

    src = np.float64([kp1[m.queryIdx].pt for m in good])
    dst = np.float64([kp2[m.trainIdx].pt for m in good])
    return src, dst


def image_corners(image):
    h, w = image.shape[:2]
    return np.float64([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def feather_blend(images, transforms, validity_masks=None):
    """H_i: кадр i → система первого кадра; чёрный цвет не означает пустоту."""
    if not images or len(images) != len(transforms):
        raise ValueError("Число изображений и преобразований должно совпадать")

    warped_corners = [project(image_corners(img), H) for img, H in zip(images, transforms)]
    all_corners = np.vstack(warped_corners)
    if not np.isfinite(all_corners).all():
        raise ValueError("Некорректное преобразование углов изображения")
    lower = np.floor(all_corners.min(axis=0)).astype(int)
    upper = np.ceil(all_corners.max(axis=0)).astype(int)
    width, height = (upper - lower + 1).tolist()
    if width <= 0 or height <= 0 or width * height > 100_000_000:
        raise ValueError("Некорректный размер панорамы")
    shift = np.array([[1, 0, -lower[0]], [0, 1, -lower[1]], [0, 0, 1]], dtype=np.float64)

    total = np.zeros((height, width, 3), dtype=np.float64)
    weights = np.zeros((height, width), dtype=np.float64)
    if validity_masks is None:
        validity_masks = [np.full(img.shape[:2], 255, np.uint8) for img in images]
    centers = [project(np.array([[(img.shape[1]-1)/2, (img.shape[0]-1)/2]]), shift @ H)[0,0]
               for img, H in zip(images, transforms)]
    for img, H, valid_mask, center_x in zip(images, transforms, validity_masks, centers):
        transform = shift @ np.asarray(H, dtype=np.float64)
        warped = cv2.warpPerspective(img, transform, (width, height))
        coverage = cv2.warpPerspective(valid_mask,
                                       transform, (width, height),
                                       flags=cv2.INTER_NEAREST)
        # Паддинг гарантирует конечное расстояние и на внешней границе холста.
        padded = cv2.copyMakeBorder(coverage, 1, 1, 1, 1,
                                    cv2.BORDER_CONSTANT, value=0)
        distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
        # Узкая зона feathering вокруг шва: меньше двоения на неидеально
        # совмещённых реальных кадрах. Центры совпадают -> равные веса.
        xdist = np.abs(np.arange(width, dtype=np.float64) - center_x)
        positional = np.exp(-np.minimum(xdist / 30.0, 600))
        weight = np.where(coverage > 0, np.minimum(distance, 16.0) * positional[None, :], 0.0)
        total += warped.astype(np.float64) * weight[..., None]
        weights += weight

    blended = np.zeros_like(total, dtype=np.float64)
    np.divide(total, weights[..., None], out=blended, where=weights[..., None] > 0)
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8), shift


def seam_feather_blend(images, transforms, validity_masks):
    """Sequential content-aware vertical seam with a narrow feather region.
    Each image has its own explicit validity mask (black pixels stay valid).
    """
    corners = np.vstack([project(image_corners(img), H) for img, H in zip(images, transforms)])
    if not np.isfinite(corners).all():
        raise ValueError('Invalid panorama corners')
    lower = np.floor(corners.min(axis=0)).astype(int)
    upper = np.ceil(corners.max(axis=0)).astype(int)
    width, height = (upper - lower + 1).tolist()
    if width <= 0 or height <= 0 or width * height > 50_000_000:
        raise ValueError('Invalid panorama canvas')
    shift = np.array([[1,0,-lower[0]], [0,1,-lower[1]], [0,0,1]],np.float64)
    canvas = np.zeros((height,width,3),np.float32)
    covered = np.zeros((height,width), np.bool_)
    xs = np.arange(width, dtype=np.float32)[None, :]
    centers = [project([[(img.shape[1]-1)/2, (img.shape[0]-1)/2]], shift @ H)[0,0] for img,H in zip(images,transforms)]
    for ind in np.argsort(centers):
        img = images[ind]
        warp = shift @ transforms[ind]
        incoming = cv2.warpPerspective(img, warp, (width,height)).astype(np.float32)
        mask = cv2.warpPerspective(validity_masks[ind],warp,(width,height),flags=cv2.INTER_NEAREST)>0
        overlap = covered & mask
        if overlap.any():
            counts = overlap.sum(axis=0)
            possible = np.flatnonzero(counts > max(15, int(.30*height)))
            if len(possible)>10:
                lo,hi=possible[0], possible[-1]
                lo=int(lo+(hi-lo)*.20); hi=int(hi-(hi-lo)*.20)
                difference = np.mean(np.abs(canvas-incoming),axis=2)
                scores = np.divide((difference*overlap).sum(axis=0),counts+1e-5)
                scores = cv2.GaussianBlur(scores.reshape(1,-1).astype(np.float32),(19,1),0).ravel()
                seam = lo + int(np.argmin(scores[lo:hi+1]))
            else:
                seam = int(np.median(np.flatnonzero(overlap.any(axis=0))))
            # Feather over 12 pixels, and use only the new image outside overlap.
            blend = np.clip((xs - seam + 6) / 12.0,0,1)
            mix = covered & mask
            canvas[mix] = canvas[mix]*(1-blend.repeat(height,axis=0)[mix,None]) + incoming[mix]*blend.repeat(height,axis=0)[mix,None]
        canvas[mask & ~covered] = incoming[mask & ~covered]
        covered |= mask
    return np.clip(np.rint(canvas),0,255).astype(np.uint8), shift

def smooth_homography(previous, current, corners, alpha=0.4):
    """EMA проекций углов: alpha=1 означает текущий кадр без сглаживания."""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha должен быть в диапазоне [0, 1]")
    if previous is None or alpha == 1:
        return np.asarray(current, dtype=np.float64).copy()
    corners = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    old_projection = project(corners, previous)
    new_projection = project(corners, current)
    if not np.isfinite(old_projection).all() or not np.isfinite(new_projection).all():
        raise ValueError("Невозможно сгладить некорректную гомографию")
    smoothed = (1 - alpha) * old_projection + alpha * new_projection
    return dlt(corners, smoothed)


def overlay(frame, texture, H, opacity=0.8):
    """H переводит углы texture в координаты кадра."""
    if not 0 <= opacity <= 1:
        raise ValueError("opacity должен быть в диапазоне [0, 1]")
    h, w = frame.shape[:2]
    warped = cv2.warpPerspective(texture, H, (w, h))
    coverage = cv2.warpPerspective(np.full(texture.shape[:2], 255, np.uint8),
                                   H, (w, h), flags=cv2.INTER_NEAREST)
    factor = (coverage.astype(np.float32) / 255.0 * opacity)[..., None]
    result = frame.astype(np.float32) * (1 - factor) + warped.astype(np.float32) * factor
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def cylindrical_projection(image, focal=None):
    """Цилиндрическая развёртка и её явная маска покрытия."""
    height, width = image.shape[:2]
    focal = float(focal if focal is not None else 0.9 * max(width, height))
    cx, cy = (width - 1) / 2, (height - 1) / 2
    ys, xs = np.indices((height, width), dtype=np.float32)
    theta = (xs - cx) / focal
    x_source = focal * np.tan(theta) + cx
    y_source = (ys - cy) / np.cos(theta) + cy
    valid = (x_source >= 0) & (x_source <= width-1) & (y_source >= 0) & (y_source <= height-1)
    curved = cv2.remap(image, x_source, y_source, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return curved, (valid.astype(np.uint8) * 255)


def stitch(images, detector='sift', ratio=0.75, seed=0):
    """Цилиндрическая панорама. DLT/RANSAC — для отбора согласованных матчей,
    перенос на цилиндре оцениваем по медиане инлаеров, чтобы не экстраполировать H
    за пределы соседних кадров."""
    if len(images) < 2:
        raise ValueError("Нужно хотя бы два кадра")
    frames, masks = zip(*(cylindrical_projection(img) for img in images))
    frames, masks = list(frames), list(masks)
    transforms, reports = [np.eye(3)], []
    for i in range(1, len(frames)):
        a, b = match_points(frames[i], frames[i-1], detector, ratio)
        H, mask = ransac_homography(a, b, seed=seed, threshold=4.0, iterations=700)
        if int(mask.sum()) < 8:
            raise ValueError(f"Слишком мало инлаеров в паре {i-1}-{i}")
        deltas = b[mask] - a[mask]
        dx, dy = np.median(deltas, axis=0)
        # На цилиндре вращение камеры — почти чистый перенос.
        transform = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float64)
        transforms.append(transforms[-1] @ transform)
        error = np.linalg.norm(project(a[mask], H) - b[mask], axis=1).mean()
        reports.append(dict(pair=[i, i-1], matches=len(a), inliers=int(mask.sum()),
                            inlier_ratio=float(mask.mean()), reprojection_px=float(error),
                            cylinder_shift=[float(dx),float(dy)]))
    pano, _ = seam_feather_blend(frames, transforms, masks)
    return pano, reports


def ar_video(reference, texture, source, output=None, detector='sift', alpha=0.4,
             display=False, output_width=320, seed=0):
    """Полный цикл AR с одним вычислением дескрипторов reference.
    Выход масштабируется для воспроизводимого запуска на обычном компьютере.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha должен быть в [0,1]")
    source = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError('Не удалось открыть видео/камеру')

    # Опорная фотография содержит больше пикселей, чем нужно для SIFT.
    ref_scale = min(1.0, 440 / max(reference.shape[:2]))
    ref = cv2.resize(reference, None, fx=ref_scale, fy=ref_scale, interpolation=cv2.INTER_AREA)
    tex = cv2.resize(texture, (ref.shape[1], ref.shape[0]))
    if detector == 'sift':
        feature, metric = cv2.SIFT_create(nfeatures=1200), cv2.NORM_L2
    elif detector == 'orb':
        feature, metric = cv2.ORB_create(nfeatures=2400), cv2.NORM_HAMMING
    else:
        raise ValueError('Неизвестный детектор')
    kref, dref = feature.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), None)
    if dref is None or len(dref) < 4:
        raise ValueError('На опорном изображении нет признаков')
    matcher = cv2.BFMatcher(metric)
    corners = image_corners(ref)
    previous, raw_previous = None, None
    writer, count, tracked = None, 0, 0
    jit_raw, jit_smooth = [], []
    prev_raw_xy, prev_smooth_xy = None, None
    reports = []
    started = time.perf_counter()
    fps_original = cap.get(cv2.CAP_PROP_FPS) or 30.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            out_w = min(w, output_width)
            out_h = int(round(h * out_w / w))
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            count += 1
            try:
                keypoints, desc = feature.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
                if desc is None or len(desc) < 2:
                    raise ValueError('Нет признаков')
                knn = matcher.knnMatch(dref, desc, k=2)
                good = [m for pair in knn if len(pair)==2 for m,n in [pair]
                        if m.distance < 0.75*n.distance]
                if len(good) < 9:
                    raise ValueError('Недостаточно совпадений')
                a = np.float64([kref[m.queryIdx].pt for m in good])
                b = np.float64([keypoints[m.trainIdx].pt for m in good])
                H, mask = ransac_homography(a,b,iterations=20, threshold=3.3, seed=seed)
                if int(mask.sum()) < 8 or mask.mean() < 0.32:
                    raise ValueError('Ненадёжная модель')
                xy = project(corners, H)
                if not np.isfinite(xy).all():
                    raise ValueError('Некорректные углы')
                area = abs(cv2.contourArea(xy.astype(np.float32)))
                if area < 0.004*(out_w*out_h) or area > 0.90*(out_w*out_h):
                    raise ValueError('Нереалистичный размер цели')
                if not cv2.isContourConvex(xy.astype(np.float32)):
                    raise ValueError('Неверная форма цели')
                if (xy[:,0].min() < -out_w*.4 or xy[:,0].max() > out_w*1.4 or
                    xy[:,1].min() < -out_h*.4 or xy[:,1].max() > out_h*1.4):
                    raise ValueError('Цель за пределами кадра')
                current = smooth_homography(previous,H,corners,alpha)
                xy_smooth = project(corners, current)
                # Первые 5 секунд записаны с неподвижной камерой.
                if count / fps_original <= 5:
                    if prev_raw_xy is not None:
                        jit_raw.append(float(np.mean(np.sum((xy-prev_raw_xy)**2,axis=1))))
                    if prev_smooth_xy is not None:
                        jit_smooth.append(float(np.mean(np.sum((xy_smooth-prev_smooth_xy)**2,axis=1))))
                prev_raw_xy,prev_smooth_xy=xy,xy_smooth
                frame = overlay(frame,tex,current)
                previous=current
                tracked+=1
            except (ValueError, np.linalg.LinAlgError, cv2.error):
                previous=None
                prev_raw_xy=prev_smooth_xy=None
            if output:
                if writer is None:
                    Path(output).parent.mkdir(parents=True, exist_ok=True)
                    writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),fps_original,(out_w,out_h))
                    if not writer.isOpened():
                        raise ValueError('Не удалось открыть выходное видео')
                writer.write(frame)
            if display:
                cv2.imshow('AR: Esc = exit',frame)
                if cv2.waitKey(1)==27:
                    break
            if count % 150 == 0:
                print(f'AR processed {count} frames, tracked {tracked}', flush=True)
    finally:
        cap.release()
        if writer is not None: writer.release()
        if display: cv2.destroyAllWindows()
    if count == 0: raise ValueError('Пустое видео')
    elapsed = time.perf_counter() - started
    return dict(frames=count, tracked=tracked, tracked_fraction=tracked/count,
                fps=count/elapsed, input_fps=float(fps_original), output_size=[out_w,out_h],
                stationary_window_s=5,
                static_rms_displacement_raw_px=float(np.sqrt(np.mean(jit_raw))) if jit_raw else None,
                static_rms_displacement_smoothed_px=float(np.sqrt(np.mean(jit_smooth))) if jit_smooth else None,
                static_displacement_pairs=len(jit_raw))


def main():
    parser = argparse.ArgumentParser(description='HW3: панорама и AR')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('panorama')
    p.add_argument('images', nargs='+')
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--detector', choices=['sift', 'orb'], default='sift')
    p.add_argument('--seed', type=int, default=0)
    p = sub.add_parser('dlt-check')
    p.add_argument('correspondences', help='JSON: src, dst (точные пары)')
    p = sub.add_parser('ar')
    p.add_argument('reference')
    p.add_argument('texture')
    p.add_argument('--source', required=True)
    p.add_argument('-o', '--output')
    p.add_argument('--alpha', type=float, default=0.4)
    p.add_argument('--ar-width', type=int, default=320)
    p.add_argument('--display', action='store_true')
    args = parser.parse_args()
    if args.command == 'panorama':
        image, report = stitch([read_image(p) for p in args.images], args.detector, seed=args.seed)
        write_image(args.output, image)
        result = dict(shape=list(image.shape), pairs=report)
    elif args.command == 'dlt-check':
        data = json.loads(Path(args.correspondences).read_text(encoding='utf-8'))
        src, dst = np.float64(data['src']), np.float64(data['dst'])
        mine = dlt(src, dst)
        library, _ = cv2.findHomography(src, dst, method=0)
        delta = float(np.linalg.norm(mine / mine[2, 2] - library / library[2, 2]))
        result = dict(frobenius=delta, passed=delta < 1e-6)
    else:
        result = ar_video(read_image(args.reference), read_image(args.texture), args.source,
                          args.output, alpha=args.alpha, display=args.display, output_width=args.ar_width)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
