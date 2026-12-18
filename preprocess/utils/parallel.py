"""Scene-level multiprocessing with progress and propagated worker errors."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing


def track_parallel_progress(func, tasks, workers):
    from tqdm import tqdm

    tasks = list(tasks)
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        return [func(task) for task in tqdm(tasks, desc="Scenes")]
    # Spawn avoids forking an already initialized TensorFlow runtime.
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(tqdm(pool.map(func, tasks), total=len(tasks), desc="Scenes"))
