"""Последовательно запускает полный набор вычислительных экспериментов."""
from experiment_1_parameter_recovery import run_experiment as experiment_1
from experiment_2_data_volume import run_experiment as experiment_2
from experiment_3_state_separability import run_experiment as experiment_3
from experiment_4_initialization import run_experiment as experiment_4

if __name__ == "__main__":
    print("\n=== Эксперимент 1: восстановление параметров ===")
    experiment_1()
    print("\n=== Эксперимент 2: объём данных ===")
    experiment_2()
    print("\n=== Эксперимент 3: различимость состояний ===")
    experiment_3()
    print("\n=== Эксперимент 4: инициализация ===")
    experiment_4()
    print("\nВсе эксперименты завершены. Результаты находятся в папке results/.")
