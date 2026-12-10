"""Запуск всех экспериментов ЛР2 (вариант 37) параллельно. Результаты -> results/."""
import os
from multiprocessing import Pool

from sim import Config, run

OUT = "results"


def job(args):
    algo, scenario, seed, dims, tag = args
    run(algo, scenario, seed, Config(can_dims=dims), OUT, tag=tag)
    return args


if __name__ == "__main__":
    jobs = []
    # основные прогоны: 3 эксперимента x 2 алгоритма, seed = 37
    for sc in ["stable", "churn", "churn_mass"]:
        for algo in ["pingpong", "can"]:
            jobs.append((algo, sc, 37, 4, None))
    # повторы эксперимента 3 с другими seed — для оценки разброса времени восстановления
    for seed in [101, 202, 303, 404]:
        for algo in ["pingpong", "can"]:
            jobs.append((algo, "churn_mass", seed, 4, f"s{seed}"))
    # дополнительно: CAN в стабильной сети при разной размерности d
    for d in [2, 3, 5, 6, 8]:
        jobs.append(("can", "stable", 37, d, f"d{d}"))
    with Pool(min(8, os.cpu_count() or 4)) as p:
        for r in p.imap_unordered(job, jobs):
            pass
