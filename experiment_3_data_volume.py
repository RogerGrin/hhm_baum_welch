import csv
import io
import statistics
import time
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib.pyplot as plt

from baum_welch import initialization_hmm, baum_welch
from generator import generate_sequence
from experiment_utils import align_states


TRUE_PI = [0.6, 0.4]
TRUE_A = [
    [0.90, 0.10],
    [0.10, 0.90]
]
TRUE_B = [
    [0.85, 0.10, 0.05],
    [0.05, 0.15, 0.80]
]


def run_one_training(observations, seed, max_iter=120, tolerance=1e-5, n_restarts=4):
    best_score = float("-inf")
    best_result = None

    for restart in range(n_restarts):
        A0, B0, pi0 = initialization_hmm(2, 3, seed=seed + restart)

        with redirect_stdout(io.StringIO()):
            A, B, pi, history = baum_welch(
                A0,
                B0,
                pi0,
                observations,
                eps=tolerance,
                max_iter=max_iter
            )

        if history[-1] > best_score:
            best_score = history[-1]
            best_result = (A, B, pi, history)

    return best_result


def run_experiment():
    lengths = [100 * i for i in range(1, 60, 3)]
    repeats = 4
    n_restarts = 4

    results = []

    print("ЭКСПЕРИМЕНТ 3. Влияние объёма данных на восстановление параметров")
    print(f"Длины последовательностей: {lengths}")
    print(f"Повторений для каждой длины: {repeats}; начальных запусков на выборку: {n_restarts}\n")

    for length in lengths:
        errors_A = []
        errors_B = []
        runtimes = []
        likelihoods = []

        for repeat in range(repeats):
            data_seed = 30000 + length * 10 + repeat
            _, observations = generate_sequence(
                TRUE_A,
                TRUE_B,
                TRUE_PI,
                length,
                seed=data_seed
            )

            start_time = time.perf_counter()
            A, B, pi, history = run_one_training(
                observations,
                seed=50000 + length * 10 + repeat,
                n_restarts=n_restarts
            )
            elapsed = time.perf_counter() - start_time

            aligned = align_states(
                TRUE_PI, TRUE_A, TRUE_B, pi, A, B
            )
            _, _, _, _, error_A, error_B, _ = aligned

            errors_A.append(error_A)
            errors_B.append(error_B)
            runtimes.append(elapsed)
            likelihoods.append(history[-1])

        mean_A = statistics.mean(errors_A)
        mean_B = statistics.mean(errors_B)
        std_A = statistics.stdev(errors_A) if repeats > 1 else 0.0
        std_B = statistics.stdev(errors_B) if repeats > 1 else 0.0
        mean_runtime = statistics.mean(runtimes)
        mean_likelihood = statistics.mean(likelihoods)

        results.append({
            "length": length,
            "mean_mae_A": mean_A,
            "std_mae_A": std_A,
            "mean_mae_B": mean_B,
            "std_mae_B": std_B,
            "mean_runtime_seconds": mean_runtime,
            "mean_log_likelihood": mean_likelihood
        })

        print(
            f"T={length:5d} | "
            f"MAE(A)={mean_A:.6f} ± {std_A:.6f} | "
            f"MAE(B)={mean_B:.6f} ± {std_B:.6f} | "
            f"время={mean_runtime:.3f} с"
        )

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)

    csv_path = results_dir / "experiment_3_data_volume.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    lengths_values = [row["length"] for row in results]
    mean_A_values = [row["mean_mae_A"] for row in results]
    mean_B_values = [row["mean_mae_B"] for row in results]
    std_A_values = [row["std_mae_A"] for row in results]
    std_B_values = [row["std_mae_B"] for row in results]

    plt.figure(figsize=(9, 5))
    plt.errorbar(
        lengths_values, mean_A_values, yerr=std_A_values,
        marker="o", capsize=4, label="MAE матрицы A"
    )
    plt.errorbar(
        lengths_values, mean_B_values, yerr=std_B_values,
        marker="s", capsize=4, label="MAE матрицы B"
    )
    plt.xlabel("Длина наблюдаемой последовательности")
    plt.ylabel("Средняя абсолютная ошибка")
    plt.title("Влияние объёма данных на восстановление параметров HMM")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "experiment_3_parameter_error.png", dpi=200)
    plt.show()

    runtime_values = [row["mean_runtime_seconds"] for row in results]

    plt.figure(figsize=(9, 5))
    plt.plot(lengths_values, runtime_values, marker="o")
    plt.xlabel("Длина наблюдаемой последовательности")
    plt.ylabel("Среднее время обучения, с")
    plt.title("Влияние длины последовательности на время обучения")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "experiment_3_runtime.png", dpi=200)
    plt.show()

    print(f"\nТаблица результатов сохранена: {csv_path}")
    print("Графики сохранены в папке results.")


if __name__ == "__main__":
    run_experiment()
