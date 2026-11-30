import math
import random
import matplotlib.pyplot as plt


def normalization_parameters(row):
    """Нормирует список так, чтобы сумма элементов была равна единице."""
    summa = sum(row)

    if summa <= 0:
        raise ValueError("Сумма элементов должна быть положительной")

    return [value / summa for value in row]


def initialization_hmm(n_states, n_symbols, seed=None):
    """Создаёт случайные начальные параметры HMM."""
    rng = random.Random(seed)

    A = []
    B = []

    for _ in range(n_states):
        row = [float(rng.randint(1, 1000)) for _ in range(n_states)]
        A.append(normalization_parameters(row))

    for _ in range(n_states):
        row = [float(rng.randint(1, 1000)) for _ in range(n_symbols)]
        B.append(normalization_parameters(row))

    pi = [float(rng.randint(1, 1000)) for _ in range(n_states)]
    pi = normalization_parameters(pi)

    return A, B, pi


def likelihood_function(c):
    """Вычисляет логарифм правдоподобия по коэффициентам масштабирования."""
    summa = 0

    for value in c:
        if value <= 0:
            raise ValueError("Коэффициент масштабирования должен быть положительным")
        summa += math.log(value)

    return summa


def forward(A, B, pi, observations):
    """Вычисляет масштабированные вероятности Forward и коэффициенты c."""
    n = len(A)
    T = len(observations)

    c = [0.0] * T
    alpha = []

    first_row = [0.0] * n

    for i in range(n):
        first_row[i] = pi[i] * B[i][observations[0]]

    c[0] = sum(first_row)
    alpha.append(normalization_parameters(first_row))

    for t in range(1, T):
        row = [0.0] * n

        for i in range(n):
            summa = 0

            for j in range(n):
                # j — предыдущее состояние, i — текущее.
                summa += alpha[t - 1][j] * A[j][i]

            row[i] = B[i][observations[t]] * summa

        # Сохраняем сумму до нормализации: она нужна для log-likelihood.
        c[t] = sum(row)
        alpha.append(normalization_parameters(row))

    return alpha, c


def backward(A, B, observations, c):
    """Вычисляет масштабированные вероятности Backward."""
    n = len(A)
    T = len(observations)

    beta = [[0.0] * n for _ in range(T)]
    beta[T - 1] = [1.0] * n

    for t in range(T - 2, -1, -1):
        row = [0.0] * n

        for i in range(n):
            summa = 0

            for j in range(n):
                summa += (
                    A[i][j]
                    * B[j][observations[t + 1]]
                    * beta[t + 1][j]
                )

            # Делим на коэффициент Forward следующего момента.
            row[i] = summa / c[t + 1]

        beta[t] = row

    return beta


def calculate_gamma(alpha, beta):
    """Вычисляет вероятности нахождения в каждом скрытом состоянии."""
    T = len(alpha)
    n = len(alpha[0])

    gamma = []

    for t in range(T):
        row = []

        for i in range(n):
            row.append(alpha[t][i] * beta[t][i])

        gamma.append(row)

    return gamma


def calculate_xi(A, B, alpha, beta, c, observations):
    """Вычисляет вероятности переходов между парами скрытых состояний."""
    T = len(alpha)
    n = len(alpha[0])

    xi = [
        [[0.0 for _ in range(n)] for _ in range(n)]
        for _ in range(T - 1)
    ]

    for t in range(T - 1):
        for i in range(n):
            for j in range(n):
                xi[t][i][j] = (
                    alpha[t][i]
                    * A[i][j]
                    * B[j][observations[t + 1]]
                    * beta[t + 1][j]
                    / c[t + 1]
                )

    return xi


def improvement_parameters(
    gamma,
    xi,
    n_states,
    n_symbols,
    observations,
    old_A,
    old_B
):
    """Выполняет M-step: обновляет pi, матрицу переходов A и эмиссий B."""
    T = len(gamma)

    A = [[0.0] * n_states for _ in range(n_states)]
    B = [[0.0] * n_symbols for _ in range(n_states)]

    pi = gamma[0].copy()

    for i in range(n_states):
        # После последнего наблюдения перехода уже нет.
        denominator = sum(gamma[t][i] for t in range(T - 1))

        if denominator <= 0:
            A[i] = old_A[i].copy()
            continue

        for j in range(n_states):
            numerator = sum(xi[t][i][j] for t in range(T - 1))
            A[i][j] = numerator / denominator

    for i in range(n_states):
        denominator = sum(gamma[t][i] for t in range(T))

        if denominator <= 0:
            B[i] = old_B[i].copy()
            continue

        for k in range(n_symbols):
            numerator = 0

            for t in range(T):
                if observations[t] == k:
                    numerator += gamma[t][i]

            B[i][k] = numerator / denominator

    return A, B, pi


def baum_welch(A, B, pi, observations, eps=1e-4, max_iter=500):
    """Обучает дискретную HMM алгоритмом Баума — Уэлча."""
    n_states = len(A)
    n_symbols = len(B[0])
    T = len(observations)

    if T == 0:
        raise ValueError("Последовательность наблюдений пуста")

    if eps <= 0 or max_iter <= 0:
        raise ValueError("eps и max_iter должны быть положительными")

    if len(B) != n_states or len(pi) != n_states:
        raise ValueError("Несоответствие размерностей параметров модели")

    if any(len(row) != n_states for row in A):
        raise ValueError("Некорректная матрица переходов")

    if any(len(row) != n_symbols for row in B):
        raise ValueError("Некорректная матрица эмиссий")

    if any(
        not isinstance(x, int) or x < 0 or x >= n_symbols
        for x in observations
    ):
        raise ValueError("Некорректное значение наблюдения")

    A = [row.copy() for row in A]
    B = [row.copy() for row in B]
    pi = pi.copy()

    alpha, c = forward(A, B, pi, observations)
    current_likelihood = likelihood_function(c)
    likelihood_history = [current_likelihood]

    for iteration in range(max_iter):
        beta = backward(A, B, observations, c)
        gamma = calculate_gamma(alpha, beta)
        xi = calculate_xi(A, B, alpha, beta, c, observations)

        new_A, new_B, new_pi = improvement_parameters(
            gamma,
            xi,
            n_states,
            n_symbols,
            observations,
            A,
            B
        )

        # Оцениваем уже обновлённую модель, а не старые параметры.
        new_alpha, new_c = forward(new_A, new_B, new_pi, observations)
        new_likelihood = likelihood_function(new_c)
        improvement = new_likelihood - current_likelihood

        monotonic_tolerance = 1e-10 * max(1.0, abs(current_likelihood))

        if improvement < -monotonic_tolerance:
            raise RuntimeError(
                "Правдоподобие уменьшилось. Проверь вычисления алгоритма."
            )

        A, B, pi = new_A, new_B, new_pi
        alpha, c = new_alpha, new_c
        current_likelihood = new_likelihood
        likelihood_history.append(current_likelihood)

        if abs(improvement) / T < eps:
            print(f"Обучение завершено на итерации {iteration + 1}")
            break
    else:
        print("Достигнуто максимальное количество итераций")

    print(f"Итоговое log-likelihood: {current_likelihood:.8f}")

    return A, B, pi, likelihood_history


def print_matrix(title, matrix, row_prefix, column_prefix):
    """Выводит матрицу с выровненными заголовками и столбцами."""
    row_names = [f"{row_prefix}{i}" for i in range(len(matrix))]
    column_names = [f"{column_prefix}{j}" for j in range(len(matrix[0]))]
    formatted = [[f"{value:.8g}" for value in row] for row in matrix]

    row_width = max(len(name) for name in row_names)
    column_widths = [
        max(
            len(column_names[j]),
            max(len(row[j]) for row in formatted)
        )
        for j in range(len(column_names))
    ]

    print(f"\n{title}")
    header = " " * (row_width + 2)
    header += "  ".join(
        column_names[j].rjust(column_widths[j])
        for j in range(len(column_names))
    )
    print(header)

    for i, row in enumerate(formatted):
        values = "  ".join(
            row[j].rjust(column_widths[j])
            for j in range(len(row))
        )
        print(f"{row_names[i].rjust(row_width)}  {values}")


def print_parameters(A, B, pi):
    """Выводит обученные параметры модели."""
    n_states = len(A)

    print("\n=== Параметры скрытой марковской модели ===")

    print_matrix("Матрица A — переходы между состояниями", A, "S", "S")
    print_matrix("Матрица B — вероятности наблюдений", B, "S", "O")

    print("\nНачальное распределение pi:")
    for i in range(n_states):
        print(f"S{i}: {pi[i]:.6f}")


def plot_likelihood(history):
    """Строит график изменения логарифма правдоподобия по итерациям."""
    iterations = range(len(history))

    plt.figure(figsize=(9, 5))
    plt.plot(iterations, history, marker="o", markersize=3, linewidth=1.5)
    plt.xlabel("Итерация (0 — начальная модель)")
    plt.ylabel("Log-likelihood")
    plt.title("Сходимость алгоритма Баума — Уэлча")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def main():
    n_states = int(input("Введите количество скрытых состояний: "))
    n_symbols = int(input("Введите количество наблюдаемых символов: "))

    if n_states <= 0 or n_symbols <= 0:
        raise ValueError("Количество состояний и символов должно быть положительным")

    observations = list(map(
        int,
        input(
            f"Введите последовательность наблюдений "
            f"(числа от 0 до {n_symbols - 1}):\n"
        ).split()
    ))

    if not observations:
        raise ValueError("Последовательность наблюдений пуста")

    A, B, pi = initialization_hmm(n_states, n_symbols, seed=42)

    best_A, best_B, best_pi, history = baum_welch(
        A,
        B,
        pi,
        observations
    )

    print_parameters(best_A, best_B, best_pi)
    plot_likelihood(history)


if __name__ == "__main__":
    main()
