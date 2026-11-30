# HW3 — отчёт

**ФИО:** Блинов Андрей Павлович 
**Платформа/CPU:** Intel Core i5-12500H;  
**Seed:** 0.  
**Источники иллюстраций:** собственная съёмка — `data/panorama/`, оригиналы — `data/panorama_original/`, лист и видео — `data/ar/`; результаты — `out/`. Контрольные изображения — предоставленные `sample_data/`.

## Панорама

Своя основная серия из **4 кадров**: `data/panorama/normal/frame0.jpg` … `frame3.jpg`, результат — `out/normal.jpg` (**1286×1342 px**). Камера преимущественно поворачивалась на месте. Серия с параллаксом из **4 кадров**: `data/panorama/parallax/frame0.jpg` … `frame3.jpg`, результат — `out/parallax.jpg` (**1526×1298 px**). Камера меняла положение; на переднем плане был человек, на заднем — здание. Изображения для обработки уменьшены до **480×640 px**; исходники сохранены отдельно. Для сравнения `cv2.Stitcher` обработал те же уменьшенные кадры: `out/normal_stitcher.jpg` и `out/parallax_stitcher.jpg`.

![Основная панорама](out/normal.jpg)

![Панорама с параллаксом](out/parallax.jpg)

| Пара | Детектор/ratio/порог | Матчей | Инлаеров % | Средняя ошибка репроекции px |
|---|---|---:|---:|---:|
| normal 1→0 | SIFT / 0.75 / 3 px | 320 | 94.69 | 0.400 |
| normal 2→1 | SIFT / 0.75 / 3 px | 350 | 95.43 | 0.342 |
| normal 3→2 | SIFT / 0.75 / 3 px | 416 | 98.08 | 0.357 |
| parallax 1→0 | SIFT / 0.75 / 3 px | 155 | 52.26 | 1.385 |
| parallax 2→1 | SIFT / 0.75 / 3 px | 96 | 34.38 | 0.843 |
| parallax 3→2 | SIFT / 0.75 / 3 px | 72 | 29.17 | 0.540 |

**Контроль DLT.** Данные: `sample_data/case1/correspondences.json` (аналогично проверены case2 и case3); команда: `python panorama.py dlt-check sample_data/case1/correspondences.json`. Разность собственной нормированной H и результата `cv2.findHomography(..., method=0)` по норме Фробениуса — приблизительно **3.57×10⁻¹⁵**, при требовании менее **10⁻⁶**. Нормализация Хартли переносит центроид в нуль и делает среднее расстояние до центра равным √2; это улучшает численную обусловленность DLT.

**Геометрия и blending.** Для каждой соседней пары оценивается H, отображающая точки одного кадра в координаты другого. Последовательные H компонуются в координатах опорного кадра; общий холст вычисляется по преобразованным углам. Отдельно через `warpPerspective` преобразуются изображение и маска его покрытия: чёрный цвет изображения не считается отсутствием данных. Перекрытия объединяются собственным feather blending. В основной серии небольшие перспективные искажения на краях и незаполненные чёрные зоны холста; явное двоение невелико. В серии с параллаксом наблюдается двоение ближнего объекта: одна гомография не согласует одновременно разные глубины при поступательном движении камеры. Сам человек также мог двигаться, поэтому эти два источника ошибки нельзя однозначно разделить. Небольшая ошибка репроекции на инлаерах сама по себе не гарантирует невидимых швов. `cv2.Stitcher` использован только для сравнительных результатов, не внутри собственного алгоритма.

## AR

Вход: `data/ar/reference.jpg` (**1381×2047**), `data/ar/texture.jpg` (**212×300**), `data/ar/moving.mp4` (**860 кадров, 1080×1920, около 30 FPS**). Выход: `out/ar.mp4` (**320×569**). Вычисления выполнены с шириной `--ar-width 320`; дескрипторы опорного изображения кэшируются. Сглаживаются проекции четырёх углов с восстановлением H через собственный DLT.

| Видео/камера | Разрешение/длина | alpha | FPS всего цикла | Кадров с целью % | RMS дрожания углов px |
|---|---|---:|---:|---:|---:|
| Без сглаживания, `moving.mp4` | 320×569 / 860 кадров (28.6 с) | 1 | 29.37 | 64.65 (556/860) | 0.934* |
| Со сглаживанием, `moving.mp4` | 320×569 / 860 кадров (28.6 с) | 0.4 | 29.57 | 64.65 (556/860) | 0.345* |

\* RMS межкадрового перемещения проекций четырёх углов измерен на первых примерно **5 секундах** видео, когда камера была относительно неподвижна. В измерение входит небольшое реальное движение камеры; это не чистая оценка шума детектора. Сглаживание уменьшает видимое дрожание, но создаёт задержку при изменении положения камеры. Если соответствий недостаточно или геометрия цели некорректна, наложение убирается; при повторном обнаружении листа появляется вновь, а не зависает на месте.

## Воспроизведение

**Единая настройка основного алгоритма:** SIFT, ratio=0.75, порог RANSAC=3 px, 500 итераций, seed=0. Панорама реализована через нормализованный DLT, собственный RANSAC, композицию H, общий холст, `cv2.warpPerspective`, маски и feather blending.

```powershell
python -m pip install -r requirements.txt
python -m pytest tests -q
python panorama.py dlt-check sample_data/case1/correspondences.json
python panorama.py panorama sample_data/case1/frame0.png sample_data/case1/frame1.png sample_data/case1/frame2.png sample_data/case1/frame3.png -o out/case1_panorama.png
python panorama.py panorama sample_data/case2/frame0.png sample_data/case2/frame1.png sample_data/case2/frame2.png sample_data/case2/frame3.png -o out/case2_panorama.png
python panorama.py panorama sample_data/case3/frame0.png sample_data/case3/frame1.png sample_data/case3/frame2.png sample_data/case3/frame3.png -o out/case3_panorama.png
python panorama.py panorama data/panorama/normal/frame0.jpg data/panorama/normal/frame1.jpg data/panorama/normal/frame2.jpg data/panorama/normal/frame3.jpg -o out/normal.jpg
python panorama.py panorama data/panorama/parallax/frame0.jpg data/panorama/parallax/frame1.jpg data/panorama/parallax/frame2.jpg data/panorama/parallax/frame3.jpg -o out/parallax.jpg
python panorama.py ar data/ar/reference.jpg data/ar/texture.jpg --source data/ar/moving.mp4 -o out/ar.mp4 --alpha 0.4 --ar-width 320
```

**Условия повторного замера AR:** оба режима запущены последовательно в одном окружении с параметрами `--ar-width 320`, SIFT, seed=0, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`; FPS включает чтение, обработку и запись видео, без отображения окна. Скорость может отличаться на другом CPU. Логи: `out/ar_alpha1_metrics.json` и `out/ar_alpha04_metrics.json`.

**Тесты:** `python -m pytest tests -q` — **14 passed**. Полный CLI `panorama` на трёх контрольных сериях из `sample_data` создаёт панорамы размером около 700×182 px. Исходники и тестовые примеры — в `data/`, `data/panorama_original/`, `sample_data/`; итоговые изображения/видео — в `out/`, код и зависимости — в корне проекта, CI — в `.github/workflows/`.

**Ограничения:** перспективное растяжение и чёрные области у краёв широких панорам; двоение при параллаксе; потеря AR-цели при сложных ракурсах и недостатке надёжных признаков; зависимость FPS от компьютера и рабочего разрешения.
