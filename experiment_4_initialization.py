"""Эксперимент 4. Чувствительность обучения к начальным параметрам."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

from baum_welch import baum_welch, initialization_hmm
from experiment_utils import align_states, mean_absolute_error
from generator import generate_sequence

TRUE_PI = [0.6, 0.4]
TRUE_A = [[0.90, 0.10], [0.10, 0.90]]
TRUE_B = [[0.72, 0.28], [0.28, 0.72]]


def run_experiment():
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    length, n_restarts = 2500, 20
    _, observations = generate_sequence(TRUE_A, TRUE_B, TRUE_PI, length, seed=6402026)
    rows = []

    for restart in range(n_restarts):
        A0, B0, pi0 = initialization_hmm(2, 2, seed=74000 + restart)
        A, B, pi, history = baum_welch(
            A0, B0, pi0, observations, eps=2e-5, max_iter=180
        )
        _, aligned_A, aligned_B, _, _, _, _ = align_states(
            TRUE_PI, TRUE_A, TRUE_B, pi, A, B
        )
        rows.append({
            "restart": restart + 1,
            "seed": 74000 + restart,
            "final_log_likelihood": history[-1],
            "iterations": len(history) - 1,
            "mae_A": mean_absolute_error(TRUE_A, aligned_A),
            "mae_B": mean_absolute_error(TRUE_B, aligned_B),
        })
        print("restart", restart + 1, rows[-1])

    with (out / "experiment_4_initialization.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)

    sorted_rows = sorted(rows, key=lambda row: row["final_log_likelihood"], reverse=True)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.scatter([r["final_log_likelihood"] for r in rows],
               [r["mae_A"] + r["mae_B"] for r in rows])
    ax.set_xlabel("Итоговый логарифм правдоподобия")
    ax.set_ylabel("Сумма MAE для A и B")
    ax.set_title("Связь качества правдоподобия и ошибки параметров")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "experiment_4_likelihood_vs_parameter_error.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar([str(r["restart"]) for r in sorted_rows],
           [r["final_log_likelihood"] for r in sorted_rows])
    ax.set_xlabel("Запуск (отсортирован по итоговому правдоподобию)")
    ax.set_ylabel("Итоговый логарифм правдоподобия")
    ax.set_title("Разброс итогов при разных случайных инициализациях")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "experiment_4_restart_scores.png", dpi=180)
    plt.close(fig)
    return rows


if __name__ == "__main__":
    run_experiment()
