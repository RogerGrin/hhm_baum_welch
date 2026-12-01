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
    n_states = len(true_pi)
    best_result = None
    best_error = float("inf")

    for order in permutations(range(n_states)):
        aligned_pi = [learned_pi[order[i]] for i in range(n_states)]
        aligned_A = [
            [learned_A[order[i]][order[j]] for j in range(n_states)]
            for i in range(n_states)
        ]
        aligned_B = [
            learned_B[order[i]].copy()
            for i in range(n_states)
        ]

        error_A = mean_absolute_error(true_A, aligned_A)
        error_B = mean_absolute_error(true_B, aligned_B)
        total_error = error_A + error_B

        if total_error < best_error:
            best_error = total_error
            best_result = (
                aligned_pi,
                aligned_A,
                aligned_B,
                mean_absolute_error(true_pi, aligned_pi),
                error_A,
                error_B,
                order
            )

    return best_result


def print_matrix(title, matrix):
    print(f"\n{title}")
    for row in matrix:
        print("  ".join(f"{value: .8g}" for value in row))
