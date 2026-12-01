import math
import random


def validate_distribution(probabilities, name):
    if not probabilities:
        raise ValueError(f"{name}: пустое распределение")

    if any(not math.isfinite(value) or value < 0 for value in probabilities):
        raise ValueError(f"{name}: вероятности должны быть конечными и неотрицательными")

    if not math.isclose(sum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"{name}: сумма вероятностей должна быть равна 1")


def sample_state(probabilities, rng):
    return rng.choices(range(len(probabilities)), weights=probabilities, k=1)[0]


def generate_sequence(A, B, pi, length, seed=None):
    if length <= 0:
        raise ValueError("Длина последовательности должна быть положительной")

    n_states = len(pi)

    if n_states == 0 or len(A) != n_states or len(B) != n_states:
        raise ValueError("Несоответствие количества скрытых состояний")

    if any(len(row) != n_states for row in A):
        raise ValueError("Некорректная матрица переходов")

    if not B or not B[0]:
        raise ValueError("Матрица эмиссий пуста")

    n_symbols = len(B[0])

    if any(len(row) != n_symbols for row in B):
        raise ValueError("Некорректная матрица эмиссий")

    validate_distribution(pi, "pi")

    for i in range(n_states):
        validate_distribution(A[i], f"A[{i}]")
        validate_distribution(B[i], f"B[{i}]")

    rng = random.Random(seed)
    hidden_states = []
    observations = []

    state = sample_state(pi, rng)

    for t in range(length):
        hidden_states.append(state)
        observations.append(sample_state(B[state], rng))

        if t < length - 1:
            state = sample_state(A[state], rng)

    return hidden_states, observations
