import csv
import io
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib.pyplot as plt

from baum_welch import initialization_hmm, baum_welch
from generator import generate_sequence
from experiment_utils import align_states, print_matrix


TRUE_PI = [0.6, 0.4]
TRUE_A = [
    [0.90, 0.10],
    [0.10, 0.90]
]
TRUE_B = [
    [0.85, 0.10, 0.05],
    [0.05, 0.15, 0.80]
]


def run_experiment():
    length = 5000
    n_restarts = 5
    max_iter = 250
    tolerance = 1e-5

    hidden_states, observations = generate_sequence(
        TRUE_A, TRUE_B, TRUE_PI, length, seed=2026
    )

    best_result = None
    best_score = float("-inf")
    restart_results = []

    print("ЭКСПЕРИМЕНТ 2. Восстановление параметров HMM")
    print(f"Длина наблюдаемой последовательности: {length}")
    print(f"Количество независимых запусков: {n_restarts}\n")

    for restart in range(n_restarts):
        A0, B0, pi0 = initialization_hmm(2, 3, seed=1000 + restart)

        with redirect_stdout(io.StringIO()):
            learned_A, learned_B, learned_pi, history = baum_welch(
                A0,
                B0,
                pi0,
                observations,
                eps=tolerance,
                max_iter=max_iter
            )

        score = history[-1]
        restart_results.append((restart + 1, score, len(history) - 1))

        print(
            f"Запуск {restart + 1:2d}: "
            f"log-likelihood = {score:.8f}, "
            f"итераций = {len(history) - 1}"
        )

        if score > best_score:
            best_score = score
            best_result = (learned_A, learned_B, learned_pi, history)

    learned_A, learned_B, learned_pi, history = best_result

    aligned = align_states(
        TRUE_PI, TRUE_A, TRUE_B,
        learned_pi, learned_A, learned_B
    )

    aligned_pi, aligned_A, aligned_B, error_pi, error_A, error_B, order = aligned

    print("\nИстинная матрица переходов A:")
    print_matrix("A_true", TRUE_A)
    print_matrix("A_learned (сопоставленные состояния)", aligned_A)

    print("\nИстинная матрица эмиссий B:")
    print_matrix("B_true", TRUE_B)
    print_matrix("B_learned (сопоставленные состояния)", aligned_B)

    print("\nОшибки восстановления:")
    print(f"MAE(A):  {error_A:.8f}")
    print(f"MAE(B):  {error_B:.8f}")
    print("pi отдельно не оценивается: используется одна последовательность, поэтому оценка начального распределения ненадёжна.")
    print(f"Лучшее log-likelihood: {best_score:.8f}")
    print(f"Сопоставление состояний: {order}")

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)

    with (results_dir / "experiment_2_restarts.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["restart", "log_likelihood", "iterations"])
        writer.writerows(restart_results)

    with (results_dir / "experiment_2_parameters.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "value"])
        writer.writerow(["MAE_A", error_A])
        writer.writerow(["MAE_B", error_B])
        writer.writerow(["best_log_likelihood", best_score])
        writer.writerow(["iterations", len(history) - 1])

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    matrices = [
        (TRUE_A, "Истинная матрица A"),
        (aligned_A, "Восстановленная матрица A"),
        (TRUE_B, "Истинная матрица B"),
        (aligned_B, "Восстановленная матрица B")
    ]

    for ax, (matrix, title) in zip(axes.flat, matrices):
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("Состояние / символ")
        ax.set_ylabel("Скрытое состояние")
        ax.set_xticks(range(len(matrix[0])))
        ax.set_yticks(range(len(matrix)))

        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", color="white")

    fig.colorbar(image, ax=axes.ravel().tolist(), label="Вероятность", shrink=0.85)
    fig.suptitle("Сравнение истинных и восстановленных параметров HMM")
    fig.savefig(results_dir / "experiment_2_parameter_comparison.png", dpi=200, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    run_experiment()
