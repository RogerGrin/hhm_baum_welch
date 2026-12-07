"""Эксперимент 1. Восстановление параметров при хорошо различимых состояниях."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

from baum_welch import baum_welch, initialization_hmm
from experiment_utils import align_states, mean_absolute_error
from generator import generate_sequence

TRUE_PI = [0.6, 0.4]
TRUE_A = [[0.90, 0.10], [0.10, 0.90]]
TRUE_B = [[0.85, 0.10, 0.05], [0.05, 0.15, 0.80]]


def run_experiment():
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    length, restarts = 6000, 12
    _, observations = generate_sequence(TRUE_A, TRUE_B, TRUE_PI, length, seed=20261201)

    records = []
    best = None
    for run in range(restarts):
        A0, B0, pi0 = initialization_hmm(2, 3, seed=1100 + run)
        A, B, pi, history = baum_welch(
            A0, B0, pi0, observations, eps=1e-5, max_iter=250
        )
        records.append((run + 1, history[-1], len(history) - 1))
        if best is None or history[-1] > best[3][-1]:
            best = (A, B, pi, history)

    A, B, pi, history = best
    aligned_pi, aligned_A, aligned_B, _, _, _, order = align_states(
        TRUE_PI, TRUE_A, TRUE_B, pi, A, B
    )
    error_A = mean_absolute_error(TRUE_A, aligned_A)
    error_B = mean_absolute_error(TRUE_B, aligned_B)

    with (out / "experiment_1_restarts.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["restart", "final_log_likelihood", "iterations"])
        writer.writerows(records)

    with (out / "experiment_1_parameter_comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["matrix", "row", "column", "true_value", "estimated_value", "absolute_error"])
        for name, true_matrix, estimated_matrix in (
            ("A", TRUE_A, aligned_A), ("B", TRUE_B, aligned_B)
        ):
            for i, row in enumerate(true_matrix):
                for j, value in enumerate(row):
                    estimated = estimated_matrix[i][j]
                    writer.writerow([name, i, j, value, estimated, abs(value - estimated)])

    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    matrices = [
        ("A: истинная", TRUE_A), ("A: оценённая", aligned_A),
        ("B: истинная", TRUE_B), ("B: оценённая", aligned_B),
    ]
    for ax, (title, matrix) in zip(axes.flat, matrices):
        ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        ax.set_title(title)
        ax.set_xticks(range(len(matrix[0])))
        ax.set_yticks(range(len(matrix)))
        ax.set_xlabel("Состояние / символ")
        ax.set_ylabel("Скрытое состояние")
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                ax.text(j, i, f"{value:.3f}", ha="center", va="center")
    fig.suptitle("Сравнение истинных и восстановленных параметров")
    fig.tight_layout()
    fig.savefig(out / "experiment_1_parameter_recovery.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(range(len(history)), history, marker="o", markersize=3)
    ax.set_xlabel("Итерация")
    ax.set_ylabel("Логарифм правдоподобия")
    ax.set_title("Сходимость лучшего запуска")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "experiment_1_convergence.png", dpi=180)
    plt.close(fig)

    summary = {
        "length": length,
        "restarts": restarts,
        "best_log_likelihood": history[-1],
        "mae_A": error_A,
        "mae_B": error_B,
        "iterations": len(history) - 1,
        "A_estimated": aligned_A,
        "B_estimated": aligned_B,
    }
    print("EXPERIMENT 1", summary)
    return summary


if __name__ == "__main__":
    run_experiment()
