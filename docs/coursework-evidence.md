# Данные к курсовой работе

Снимок исходного кода от 13 декабря 2026 года. Таблицы сохраняют результаты разных серий испытаний. Сравнение методов от 6 декабря проведено до уточнения алгоритма выделения первого отскока. Для пересчёта натурных треков с кадров нужны оригиналы видео. Таблицы и диагностические треки доступны в этой копии.

Исходные таблицы приведены в каталоге [data/results](../data/results).

- Таблица 5.1. В synthetic-mechanics/results находятся [comparison.csv](../data/results/synthetic-mechanics/results/comparison.csv) с заданными величинами, оценками и допусками для 54 сравнений и summary.csv со статусами 20 файлов. Для проверки сравнивают модуль signed_error с absolute_tolerance.
- Таблица 5.2 и рисунок А.1. В physics-board-2026-11-26/all-drops находятся [first_flights.csv](../data/results/physics-board-2026-11-26/all-drops/first_flights.csv) и [first_two_bounces.csv](../data/results/physics-board-2026-11-26/all-drops/first_two_bounces.csv). Сбросы сопоставляют по id, группы сортируют по численному значению fps. Пустые ячейки означают отсутствие оценки. Использованы g_nominal, g_partial_unc, e_height и e_contact_nominal. При расчёте медиан по 25 сбросам отбирают частоты от 60 кадров/с и строки с обеими оценками.
- Рисунок 5.2. В диагностическом треке [spring_track.csv](../data/results/spring_2026-12-09_windows/IMG_0532.MOV/spring_track.csv) использованы t, y_bob_px и coordinate_fit_px. Остаток равен y_bob_px минус coordinate_fit_px. В period_diagnostics.csv собраны периоды пяти пусков.
- Таблица 5.3. В таблице [archive.csv](../data/results/pixel7-cv-study/archive.csv) отбирают split = test и по каждому method подсчитывают истинные значения fall_with_window_ok и bounce_with_window_ok. Разметка и протокол находятся в docs/shooting/cv_study.
- В atwood_first_240fps_windows_final приведены треки по отражению, в atwood_2026-12-09_240fps_window — данные отдельного пуска IMG_0519.
