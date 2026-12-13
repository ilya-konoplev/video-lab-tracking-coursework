"""Построить рисунки отчёта из CSV исследовательского прогона."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

METHODS = {
    "S100": "HSV S100",
    "S75": "HSV S75",
    "hybrid": "Гибрид",
    "template_seeded": "Шаблон",
    "flow_seeded": "Поток LK",
}
COLORS = ("#24496b", "#527ca2", "#2a896b", "#a05c23", "#7d5391")
SCENARIOS_RU = {
    "clean": "Чистая сцена",
    "low_saturation": "Бледный мяч",
    "blur": "Смаз",
    "distractor": "Двойник",
    "identity_loss": "Исчезновение и двойник",
    "partial_release": "Частично закрытое отпускание",
    "release_occlusion": "Закрытое отпускание",
    "contact_occlusion": "Скрытый первый контакт",
    "apex_occlusion": "Скрытая вершина",
    "exit_frame": "Выход из кадра",
    "camera_motion": "Движение камеры",
    "hard_negative": "Только двойник",
}


def save(fig, target):
    fig.savefig(target, dpi=175, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def archive_figure(archive, target):
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.5), layout="constrained", sharey=True)
    names = list(METHODS.values())
    positions = np.arange(len(names))
    for group, ax in zip(["development", "test"], axes, strict=True):
        rows = archive.loc[archive.split == group]
        n = len(rows.id.unique())
        sums = rows.groupby("method")[["fall_with_window_ok", "bounce_with_window_ok",
                                       "pts_fall_with_window_ok"]].sum().reindex(METHODS)
        fall, bounce = sums.fall_with_window_ok.to_numpy(), sums.bounce_with_window_ok.to_numpy()
        ax.bar(positions - .17, fall, width=.32, color="#a6c5dc", label="Отпускание и касание")
        ax.bar(positions + .17, bounce, width=.32, color="#24496b", label="Первый отскок")
        ax.scatter(positions - .17, sums.pts_fall_with_window_ok, marker="_", s=150, linewidth=1.5, color="#c4592d",
                   label="Падение по условным PTS", zorder=3)
        ax.set_xticks(positions, names, rotation=20, ha="right")
        ax.set_title(("Разработка" if group == "development" else "Проверка") + f", {n} интервалов", loc="left")
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylabel("Число принятых интервалов")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    save(fig, target)


def matrix(ax, values, methods, scenarios, title, *, cmap):
    image = ax.imshow(values.filled(0), vmin=0, vmax=100, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(methods)), [METHODS[m] for m in methods], rotation=16, ha="right")
    ax.set_yticks(range(len(scenarios)), [SCENARIOS_RU[s] for s in scenarios])
    ax.set_title(title, fontsize=11, loc="left")
    for (i, j), _ in np.ndenumerate(values):
        value = values[i, j]
        masked = np.ma.is_masked(value)
        ax.text(j, i, "—" if masked else f"{value:.0f}",
                ha="center", va="center", fontsize=8,
                color="#18222b" if masked or value < 60 else "#ffffff")
    ax.tick_params(length=0)
    return image


def synthetic_figure(synth, target):
    synth = synth.loc[synth.split == "test"]
    methods = list(METHODS)
    scenarios = [s for s in SCENARIOS_RU if s in set(synth.scenario)]
    grouped = synth.groupby(["scenario", "method"]).sum(numeric_only=True)

    def percent(num, den):
        series = 100 * grouped[num].div(grouped[den].replace(0, np.nan))
        rectangular = series.unstack().reindex(index=scenarios, columns=methods)
        if "hard_negative" in scenarios:
            rectangular.loc["hard_negative", ["template_seeded", "flow_seeded"]] = np.nan
        return np.ma.masked_invalid(rectangular.to_numpy())

    fig, axes = plt.subplots(1, 2, figsize=(11.5, .34 * len(scenarios) + 1.5), layout="constrained")
    first = matrix(axes[0], percent("within_quarter_radius", "visible_n"), methods, scenarios,
                   "Попадание в четверть радиуса, %", cmap="Blues")
    second = matrix(axes[1], percent("false_absent", "absent_n"), methods, scenarios,
                    "Ложные находки при отсутствии цели, %", cmap="Oranges")
    axes[1].tick_params(labelleft=False)
    for ax, mappable in zip(axes, [first, second], strict=True):
        fig.colorbar(mappable, ax=ax, shrink=.76, ticks=[0, 25, 50, 75, 100])
    save(fig, target)


def physics_figure(synth, target):
    test = synth.loc[(synth.split == "test") & (synth.scenario == "clean")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for y, (method, color) in enumerate(zip(METHODS, COLORS, strict=True)):
        selected = test.loc[(test.method == method) & test.fall_with_window_ok]
        for offset, event, marker in ((-.19, "release", "o"), (0, "first", "^"), (.19, "second", "s")):
            eligible = selected.loc[selected.bounce_with_window_ok] if event == "second" else selected
            values = eligible[f"{event}_error_frames"].dropna()
            axes[0].scatter(values, y + np.full(len(values), offset), color=color, marker=marker, s=22, alpha=.72)
        relative = selected.g_m_s2_error / selected.g_m_s2_reference * 100
        axes[1].scatter(relative, np.full(len(relative), y), color=color, s=22, alpha=.72)
    axes[0].set_xlabel("Оценка минус эталон, кадры")
    axes[1].set_xlabel("Отклонение оценки g, %")
    axes[0].set_title("Время событий", loc="left")
    axes[1].set_title("Ускорение по подгонке падения", loc="left")
    for marker, label in [("o", "Отпускание"), ("^", "Первый контакт"), ("s", "Второй контакт")]:
        axes[0].scatter([], [], marker=marker, color="#333333", label=label, s=20)
    axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -.2), ncol=3, fontsize=8)
    for ax in axes:
        ax.axvline(0, color="#7b8690", linewidth=.8)
        ax.set_yticks(range(len(METHODS)), list(METHODS.values()))
        ax.set_ylim(len(METHODS) - .55, -.55)
        ax.grid(axis="y", alpha=.2)
    save(fig, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archive = pd.read_csv(args.results / "archive.csv")
    synthetic = pd.read_csv(args.results / "synthetic.csv")
    archive_figure(archive, args.output / "archive_acceptance.png")
    synthetic_figure(synthetic, args.output / "synthetic_detection.png")
    physics_figure(synthetic, args.output / "synthetic_physics.png")


if __name__ == "__main__":
    main()
