# Lab Tracking

Комплекс учебных экспериментов по механике с обработкой видеозаписей
методами компьютерного зрения. Программа восстанавливает траектории
цветных меток, калибрует время и масштаб по параметрам съёмки и замерам,
рассчитывает физические величины и формирует отчёт с графиками.

Пакетная обработка охватывает десять моделей. В локальном приложении Streamlit
доступны 12 учебных сценариев на девяти моделях. В каждом сценарии можно
сохранить свой расчёт, выполнить контрольный опыт и сравнить результаты.
Для падения и первого отскока доступен режим с ручным уточнением событий.

## Запуск

Понадобятся [uv](https://docs.astral.sh/uv/), Python 3.12 и FFmpeg с `ffprobe`
для проверки временной шкалы видео. Выполните из корня проекта:

```sh
uv sync --locked
uv run --locked streamlit run app.py --server.address 127.0.0.1
```

Откройте [каталог опытов](http://127.0.0.1:8501). Измерения и попытки
сохраняются локально. Порядок съёмки, загрузки и самопроверки описан
в [инструкции к приложению](docs/didactics/run.md).

## Проверка без собственных видео

```sh
uv run --locked python check_env.py --headless
uv run --locked python -m unittest discover -v
uv run --locked python -m tests.test_physics
uv run --locked python -c 'from tests.test_pipeline import test_pipeline; test_pipeline()'
```

Чтобы самостоятельно получить отчёты по десяти моделям, создайте независимый
синтетический набор и обработайте его общей пакетной командой:

```sh
uv run --locked python -m tests.mechanics_reference --outdir data/results/reproduction/inbox
uv run --locked python -m src.process_inbox --source synthetic \
  --inbox data/results/reproduction/inbox --outdir data/results/reproduction/reports
```

[Протокол испытаний](docs/mechanics-validation.md) содержит эталоны и допуски.
Синтетический прогон проверяет восстановление известных параметров в заданных
условиях. Для оценки точности на реальных установках нужны независимые замеры
времени и масштаба, а для оценки учебного применения нужна апробация.

## Документация

- [Архитектура](docs/architecture.md) и [контракт отчёта](docs/result-contract.md).
- [Входные видео и замеры](data/videos/inbox/README.md).
- [Карточки опытов](docs/didactics/student-materials.md) и
  [каталог учебных сценариев](docs/didactics/task-catalog.md).
- [Данные к таблицам и рисункам курсовой](docs/coursework-evidence.md).
- [Снимки интерфейса и приёмка](docs/didactics/stage10-acceptance.md#браузерная-проверка).

Для проверки файлов электронного приложения из корня распакованной копии
выполните `shasum -a 256 -c SHA256SUMS.txt`.
