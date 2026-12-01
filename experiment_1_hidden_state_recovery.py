import csv
import io
from contextlib import redirect_stdout
from itertools import permutations
from pathlib import Path

import matplotlib.pyplot as plt

from baum_welch import (
    initialization_hmm,
    baum_welch,
    forward,
    backward,
    calculate_gamma,
)
from generator import generate_sequence


TRUE_PI = [0.6, 0.4]
TRUE_A = [
    [0.92, 0.08],
    [0.12, 0.88],
]
TRUE_B = [
    [0.85, 0.10, 0.05],
    [0.05, 0.15, 0.80],
]


def align_states(true_states, predicted_states, n_states):
    """Сопоставляет метки обученных состояний истинным меткам."""
    best_order = None
    best_accuracy = -1.0

    for order in permutations(range(n_states)):
        remapping = {old_state: new_state for new_state, old_state in enumerate(order)}
        aligned = [remapping[state] for state in predicted_states]
        accuracy = sum(
            true == predicted
            for true, predicted in zip(true_states, aligned)
        ) / len(true_states)

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_order = order
            best_predictions = aligned

    return best_predictions, best_order, best_accuracy


def calculate_metrics(true_states, predicted_states, n_states):
    """Вычисляет accuracy, precision, recall и F1 для каждого состояния."""
    confusion = [[0] * n_states for _ in range(n_states)]

    for true, predicted in zip(true_states, predicted_states):
        confusion[true][predicted] += 1

    total = len(true_states)
    accuracy = sum(confusion[i][i] for i in range(n_states)) / total
    metrics = []

    for state in range(n_states):
        true_positive = confusion[state][state]
        false_positive = sum(confusion[i][state] for i in range(n_states)) - true_positive
        false_negative = sum(confusion[state]) - true_positive

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        metrics.append({
            "state": state,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(confusion[state]),
        })

    majority_count = max(sum(row) for row in confusion)
    majority_baseline = majority_count / total

    return accuracy, majority_baseline, confusion, metrics


def run_best_training(observations, n_states, n_symbols, n_restarts=8):
    """Обучает несколько моделей и выбирает модель с лучшим log-likelihood."""
    best_score = float("-inf")
    best_result = None

    for restart in range(n_restarts):
        A0, B0, pi0 = initialization_hmm(
            n_states,
            n_symbols,
            seed=4100 + restart,
        )

        with redirect_stdout(io.StringIO()):
            A, B, pi, history = baum_welch(
                A0,
                B0,
                pi0,
                observations,
                eps=1e-5,
                max_iter=300,
            )

        if history[-1] > best_score:
            best_score = history[-1]
            best_result = (A, B, pi, history)

    return best_result


def run_experiment():
    n_states = len(TRUE_PI)
    n_symbols = len(TRUE_B[0])
    sequence_length = 3000
    n_restarts = 8
    display_length = 250

    true_states, observations = generate_sequence(
        TRUE_A,
        TRUE_B,
        TRUE_PI,
        sequence_length,
        seed=202611,
    )

    learned_A, learned_B, learned_pi, history = run_best_training(
        observations,
        n_states,
        n_symbols,
        n_restarts,
    )

    alpha, c = forward(learned_A, learned_B, learned_pi, observations)
    beta = backward(learned_A, learned_B, observations, c)
    gamma = calculate_gamma(alpha, beta)

    raw_predictions = [
        max(range(n_states), key=lambda state: gamma[t][state])
        for t in range(sequence_length)
    ]

    predictions, state_order, accuracy = align_states(
        true_states,
        raw_predictions,
        n_states,
    )

    aligned_gamma = []
    for row in gamma:
        aligned_gamma.append([row[state_order[state]] for state in range(n_states)])

    accuracy, majority_baseline, confusion, metrics = calculate_metrics(
        true_states,
        predictions,
        n_states,
    )

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)

    predictions_path = results_dir / "experiment_1_state_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "time",
            "observation",
            "true_state",
            "predicted_state",
            "gamma_state_0",
            "gamma_state_1",
        ])
        for t in range(sequence_length):
            writer.writerow([
                t,
                observations[t],
                true_states[t],
                predictions[t],
                aligned_gamma[t][0],
                aligned_gamma[t][1],
            ])

    metrics_path = results_dir / "experiment_1_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "value"])
        writer.writerow(["accuracy", accuracy])
        writer.writerow(["majority_baseline_accuracy", majority_baseline])
        writer.writerow(["log_likelihood", history[-1]])
        writer.writerow(["iterations", len(history) - 1])
        writer.writerow(["n_restarts", n_restarts])
        for item in metrics:
            writer.writerow([f"precision_state_{item['state']}", item["precision"]])
            writer.writerow([f"recall_state_{item['state']}", item["recall"]])
            writer.writerow([f"f1_state_{item['state']}", item["f1"]])

    print("ЭКСПЕРИМЕНТ 1. Восстановление скрытых режимов по наблюдениям")
    print(f"Длина последовательности: {sequence_length}")
    print(f"Количество начальных запусков: {n_restarts}")
    print(f"Итераций лучшего запуска: {len(history) - 1}")
    print(f"Итоговое log-likelihood: {history[-1]:.6f}")
    print(f"Сопоставление меток состояний: {state_order}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Baseline (всегда выбирать самый частый класс): {majority_baseline:.4f}")

    print("\nМетрики по состояниям:")
    for item in metrics:
        print(
            f"S{item['state']}: "
            f"precision={item['precision']:.4f}, "
            f"recall={item['recall']:.4f}, "
            f"F1={item['f1']:.4f}, "
            f"support={item['support']}"
        )

    print("\nМатрица ошибок (строки — истинные состояния, столбцы — предсказанные):")
    for row in confusion:
        print(*row)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    time_points = range(display_length)

    axes[0].step(
        time_points,
        true_states[:display_length],
        where="post",
        label="Истинное скрытое состояние",
        linewidth=1.5,
    )
    axes[0].step(
        time_points,
        predictions[:display_length],
        where="post",
        label="Оценка по Gamma",
        linestyle="--",
        linewidth=1.2,
    )
    axes[0].set_yticks(range(n_states))
    axes[0].set_ylabel("Скрытое состояние")
    axes[0].set_title("Истинные и восстановленные скрытые режимы")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        time_points,
        [row[0] for row in aligned_gamma[:display_length]],
        label="P(S0 | O)",
    )
    axes[1].plot(
        time_points,
        [row[1] for row in aligned_gamma[:display_length]],
        label="P(S1 | O)",
    )
    axes[1].set_xlabel("Момент времени")
    axes[1].set_ylabel("Апостериорная вероятность")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_title("Вероятности скрытых состояний Gamma")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(results_dir / "experiment_1_hidden_states.png", dpi=200)
    plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(confusion, cmap="Blues")
    ax.set_xlabel("Предсказанное состояние")
    ax.set_ylabel("Истинное состояние")
    ax.set_title("Матрица ошибок восстановления скрытых состояний")
    ax.set_xticks(range(n_states))
    ax.set_yticks(range(n_states))

    for i in range(n_states):
        for j in range(n_states):
            ax.text(j, i, str(confusion[i][j]), ha="center", va="center")

    fig.colorbar(image, ax=ax, label="Количество наблюдений")
    fig.tight_layout()
    fig.savefig(results_dir / "experiment_1_confusion_matrix.png", dpi=200)
    plt.show()
    plt.close(fig)

    print(f"\nТаблица предсказаний: {predictions_path}")
    print(f"Таблица метрик: {metrics_path}")
    print("Графики сохранены в папке results.")


if __name__ == "__main__":
    run_experiment()
