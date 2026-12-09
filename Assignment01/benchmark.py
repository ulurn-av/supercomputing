
import os
import subprocess
import itertools
import statistics
import csv
import hashlib
import random

THREADS = [1, 2, 4, 8, 11]
SCHEDULES = [
    "static",
    "static,1", "static,10", "static,100",
    "dynamic,1", "dynamic,10", "dynamic,100",
    "guided,1", "guided,10", "guided,100"
]
COLLAPSE = [0, 1]
REPEATS = 3

def run(binary, env):
    result = subprocess.check_output(
        [binary, "2000", "2000", "1"],
        env=env,
        text=True
    )
    return float(result.split("render_s=")[1].split()[0])

def image_hash():
    with open("raytracing.jpg", "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

# Последовательная версия — точка отсчёта
baseline = statistics.median([
    run("./build/test/minirt-test", os.environ.copy())
    for _ in range(REPEATS)
])

reference_hash = image_hash()

print(f"Sequential: {baseline:.6f} s")

configs = list(itertools.product(
    THREADS, SCHEDULES, COLLAPSE
))

random.Random(42).shuffle(configs)

with open("benchmark_results.csv", "w") as f:
    writer = csv.writer(f)

    writer.writerow([
        "threads", "schedule", "collapse",
        "time1", "time2", "time3",
        "median_s", "speedup", "efficiency",
        "correct", "baseline_s"
    ])

    for i, (threads, schedule, collapse) in enumerate(configs):
        env = os.environ.copy()
        env.update({
            "OMP_NUM_THREADS": str(threads),
            "OMP_DYNAMIC": "FALSE",
            "OMP_SCHEDULE": schedule,
            "RT_COLLAPSE": str(collapse)
        })

        times = []
        correct = True

        for _ in range(REPEATS):
            times.append(run(
                "./build/test/minirt-test-omp", env
            ))
            correct = correct and (
                image_hash() == reference_hash
            )

        median = statistics.median(times)
        speedup = baseline / median
        efficiency = speedup / threads

        writer.writerow([
            threads, schedule, collapse,
            *times, median, speedup,
            efficiency, correct, baseline
        ])
        f.flush()

        print(
            f"[{i+1}/{len(configs)}] "
            f"threads={threads:2} "
            f"schedule={schedule:12} "
            f"collapse={collapse} "
            f"time={median:.4f}s "
            f"speedup={speedup:.2f} "
            f"correct={correct}",
            flush=True
        )

