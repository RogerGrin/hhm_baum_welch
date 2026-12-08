"""Эксперимент 2. Влияние длины наблюдаемой последовательности."""

import csv
import statistics
import time
from pathlib import Path

import matplotlib.pyplot as plt

from baum_welch import baum_welch, initialization_hmm
from experiment_utils import align_states, mean_absolute_error
from generator import generate_sequence

TRUE_PI = [0.6, 0.4]
TRUE_A = [[0.90, 0.10], [0.10, 0.90]]
TRUE_B = [[0.85, 0.10, 0.05], [0.05, 0.15, 0.80]]
LENGTHS = [100, 250, 500, 1000, 2000, 4000]


def train_best(observations, seed, n_restarts=3):
    best = None
    for r in range(n_restarts):
        A0, B0, pi0 = initialization_hmm(2, 3, seed=seed + r)
        result = baum_welch(A0, B0, pi0, observations, eps=2e-5, max_iter=180)
        if best is None or result[3][-1] > best[3][-1]:
            best = result
    return best


def run_experiment():
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    repeats, restarts = 10, 4
    rows = []
    # Для каждого повтора генерируется одна длинная последовательность;
    # выборки меньшей длины являются её префиксами.
    datasets = [generate_sequence(
        TRUE_A, TRUE_B, TRUE_PI, max(LENGTHS), seed=22000 + repeat
    )[1] for repeat in range(repeats)]
    for length in LENGTHS:
        errors_A, errors_B, runtimes = [], [], []
        for repeat in range(repeats):
            observations = datasets[repeat][:length]
            start = time.perf_counter()
            A, B, pi, history = train_best(
                observations, seed=32000 + length * 10 + repeat,
                n_restarts=restarts
            )
            runtimes.append(time.perf_counter() - start)
            _, aligned_A, aligned_B, _, _, _, _ = align_states(
                TRUE_PI, TRUE_A, TRUE_B, pi, A, B
            )
            errors_A.append(mean_absolute_error(TRUE_A, aligned_A))
            errors_B.append(mean_absolute_error(TRUE_B, aligned_B))
        rows.append({
            "length": length,
            "mae_A_mean": statistics.mean(errors_A),
            "mae_A_sd": statistics.stdev(errors_A),
            "mae_B_mean": statistics.mean(errors_B),
            "mae_B_sd": statistics.stdev(errors_B),
            "runtime_mean_seconds": statistics.mean(runtimes),
            "runtime_sd_seconds": statistics.stdev(runtimes),
            "repeats": repeats,
            "restarts_per_repeat": restarts,
        })
        print("T", length, rows[-1])

    with (out / "experiment_2_data_volume.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.errorbar([r["length"] for r in rows], [r["mae_A_mean"] for r in rows],
                yerr=[r["mae_A_sd"] for r in rows], marker="o", capsize=4,
                label="MAE матрицы A")
    ax.errorbar([r["length"] for r in rows], [r["mae_B_mean"] for r in rows],
                yerr=[r["mae_B_sd"] for r in rows], marker="s", capsize=4,
                label="MAE матрицы B")
    ax.set_xlabel("Длина последовательности T")
    ax.set_ylabel("Средняя абсолютная ошибка")
    ax.set_title("Точность восстановления параметров и объём данных")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "experiment_2_error_vs_length.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.errorbar([r["length"] for r in rows], [r["runtime_mean_seconds"] for r in rows],
                yerr=[r["runtime_sd_seconds"] for r in rows], marker="o", capsize=4)
    ax.set_xlabel("Длина последовательности T")
    ax.set_ylabel("Среднее время, с")
    ax.set_title("Время обучения в зависимости от длины последовательности")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "experiment_2_runtime_vs_length.png", dpi=180)
    plt.close(fig)
    return rows


if __name__ == "__main__":
    run_experiment()
