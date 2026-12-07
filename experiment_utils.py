"""Общие средства оценки и сопоставления скрытых меток."""

from itertools import permutations


def mean_absolute_error(first, second):
    values = []
    for i in range(len(first)):
        if isinstance(first[i], list):
            for j in range(len(first[i])):
                values.append(abs(first[i][j] - second[i][j]))
        else:
            values.append(abs(first[i] - second[i]))
    return sum(values) / len(values) if values else 0.0


def align_states(true_pi, true_A, true_B, learned_pi, learned_A, learned_B):
    """Переставляет метки обученных состояний, минимизируя суммарную MAE."""
    n_states = len(true_pi)
    best = None
    best_error = float("inf")
    for order in permutations(range(n_states)):
        aligned_pi = [learned_pi[order[i]] for i in range(n_states)]
        aligned_A = [[learned_A[order[i]][order[j]] for j in range(n_states)]
                     for i in range(n_states)]
        aligned_B = [learned_B[order[i]][:] for i in range(n_states)]
        # pi оценивается по одному начальному состоянию последовательности,
        # поэтому не используется ни для сопоставления меток, ни для оценки A/B.
        error = (mean_absolute_error(true_A, aligned_A)
                 + mean_absolute_error(true_B, aligned_B)) / 2
        if error < best_error:
            best_error = error
            best = (
                aligned_pi,
                aligned_A,
                aligned_B,
                mean_absolute_error(true_pi, aligned_pi),
                mean_absolute_error(true_A, aligned_A),
                mean_absolute_error(true_B, aligned_B),
                order,
            )
    return best


def decode_states(A, B, pi, observations):
    from baum_welch import forward, backward, calculate_gamma
    alpha, scale = forward(A, B, pi, observations)
    beta = backward(A, B, observations, scale)
    gamma = calculate_gamma(alpha, beta)
    return [max(range(len(row)), key=row.__getitem__) for row in gamma]


def accuracy(first, second):
    return sum(a == b for a, b in zip(first, second)) / len(first)
