"""Эксперимент 3. Влияние различимости скрытых состояний."""

import csv
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

from baum_welch import baum_welch, initialization_hmm
from experiment_utils import align_states, accuracy, decode_states, mean_absolute_error
from generator import generate_sequence

TRUE_A = [[0.92, 0.08], [0.08, 0.92]]
TRUE_PI = [0.5, 0.5]
SEPARATION_LEVELS = [0.98, 0.90, 0.80, 0.70, 0.60, 0.50]


def run_experiment():
    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    length, repeats, restarts = 2500, 4, 3
    rows = []

    for p in SEPARATION_LEVELS:
        true_B = [[p, 1.0 - p], [1.0 - p, p]]
        errors_A, errors_B, state_scores = [], [], []
        for repeat in range(repeats):
            true_states, observations = generate_sequence(
                TRUE_A, true_B, TRUE_PI, length,
                seed=43000 + int(p * 1000) * 10 + repeat
            )
            best = None
            for restart in range(restarts):
                A0, B0, pi0 = initialization_hmm(
                    2, 2, seed=53000 + int(p * 1000) * 10 + repeat * restarts + restart
                )
                result = baum_welch(A0, B0, pi0, observations,
                                    eps=2e-5, max_iter=150)
                if best is None or result[3][-1] > best[3][-1]:
                    best = result
            A, B, pi, history = best
            _, aligned_A, aligned_B, _, _, _, order = align_states(
                TRUE_PI, TRUE_A, true_B, pi, A, B
            )
            errors_A.append(mean_absolute_error(TRUE_A, aligned_A))
            errors_B.append(mean_absolute_error(true_B, aligned_B))
            raw_predictions = decode_states(A, B, pi, observations)
            inverse_order = {learned: true for true, learned in enumerate(order)}
            predictions = [inverse_order[state] for state in raw_predictions]
            state_scores.append(accuracy(true_states, predictions))

        tv_distance = 0.5 * sum(abs(true_B[0][k] - true_B[1][k]) for k in range(2))
        row = {
            "p": p,
            "total_variation_distance": tv_distance,
            "length": length,
            "mae_A_mean": statistics.mean(errors_A),
            "mae_A_sd": statistics.stdev(errors_A),
            "mae_B_mean": statistics.mean(errors_B),
            "mae_B_sd": statistics.stdev(errors_B),
            "hidden_state_accuracy_mean": statistics.mean(state_scores),
            "hidden_state_accuracy_sd": statistics.stdev(state_scores),
            "repeats": repeats,
            "restarts_per_repeat": restarts,
        }
        rows.append(row)
        print("separation", row)

    with (out / "experiment_3_state_separability.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)

    x = [r["total_variation_distance"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.errorbar(x, [r["hidden_state_accuracy_mean"] for r in rows],
                yerr=[r["hidden_state_accuracy_sd"] for r in rows],
                marker="o", capsize=4)
    ax.axhline(0.5, linestyle="--", linewidth=1, label="Случайный уровень для двух состояний")
    ax.set_xlabel("Расстояние полной вариации между строками B")
    ax.set_ylabel("Точность восстановления скрытых состояний")
    ax.set_title("Различимость эмиссий и восстановление скрытых состояний")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "experiment_3_state_accuracy_vs_separation.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.errorbar(x, [r["mae_B_mean"] for r in rows],
                yerr=[r["mae_B_sd"] for r in rows], marker="s", capsize=4,
                label="MAE матрицы B")
    ax.errorbar(x, [r["mae_A_mean"] for r in rows],
                yerr=[r["mae_A_sd"] for r in rows], marker="o", capsize=4,
                label="MAE матрицы A")
    ax.set_xlabel("Расстояние полной вариации между строками B")
    ax.set_ylabel("Средняя абсолютная ошибка")
    ax.set_title("Точность оценки параметров при разной различимости состояний")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "experiment_3_parameter_error_vs_separation.png", dpi=180)
    plt.close(fig)
    return rows


if __name__ == "__main__":
    run_experiment()
