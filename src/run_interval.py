"""Запустить существующий трекер для одного интервала из CSV-разметки.

Временный фрагмент кодируется без потерь и удаляется после анализа; исходник
не меняется. Границы таблицы — секунды воспроизведения исходного файла.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def extract_interval(source: Path, start: float, end: float, fragment: Path) -> None:
    """Сохранить кадры окна без перекодирования с потерями и округления до fps."""
    probe = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=color_range', '-of', 'json', str(source),
    ], text=True)
    color_range = json.loads(probe)['streams'][0].get('color_range')
    # У Pixel полный диапазон: без этого FFmpeg пересчитывает его в ограниченный.
    range_args = ['-color_range', 'pc'] if color_range == 'pc' else []
    subprocess.run([
        'ffmpeg', '-v', 'error', '-ss', str(start), '-i', str(source),
        '-t', str(end - start), '-map', '0:v:0', '-an', '-map_metadata', '-1',
        '-c:v', 'ffv1', *range_args, '-fps_mode', 'passthrough', '-enc_time_base', 'filter',
        str(fragment),
    ], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path, help='CSV с разметкой интервалов')
    parser.add_argument('id', help='например, 240-01')
    parser.add_argument('--outdir', type=Path, default=None)
    parser.add_argument('--config', type=Path, default=None)
    args = parser.parse_args()

    with args.manifest.open(encoding='utf-8', newline='') as f:
        matches = [row for row in csv.DictReader(f) if row['id'] == args.id]
    if len(matches) != 1:
        parser.error('В таблице должна быть ровно одна строка с таким id')
    row = matches[0]
    source = args.manifest.parent / row['исходник']
    start = float(row['начало_воспроизведения_с'])
    end = float(row['конец_воспроизведения_с'])
    capture_fps = float(row['fps_съёмки_тег'])
    if not source.is_file() or start < 0 or end <= start or capture_fps <= 0:
        parser.error('Проверьте исходный файл, границы и частоту в таблице')
    outdir = args.outdir or Path('data/results/26-11-26') / args.id

    with tempfile.TemporaryDirectory(prefix='lab-tracking-') as temp_dir:
        fragment = Path(temp_dir) / 'interval.mkv'
        # Декодируем начиная с ближайшего ключевого кадра и отбрасываем лишнее.
        # passthrough не создаёт и не удаляет кадры для выравнивания частоты.
        extract_interval(source, start, end, fragment)
        command = [sys.executable, '-m', 'src.run', str(fragment), '--fps',
                   str(capture_fps), '--outdir', str(outdir)]
        if args.config:
            command += ['--config', str(args.config)]
        subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
