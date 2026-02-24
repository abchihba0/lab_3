import threading
import queue
import time 
import os
import numpy as np

from producer import producer_task
from consumer import consumer_task
from gaussian import gaussian_kernel, apply_kernel_block
from utils import load_image, save_image


def process_single(image, kernel):

    h = image.shape[0]
    return apply_kernel_block(image, kernel, 0, h)


def process_parallel(image, kernel, block_size=100):

    num_workers = os.cpu_count()
    task_queue = queue.Queue()
    results = {}
    lock = threading.Lock()

    workers = []

    for _ in range(num_workers):
        t = threading.Thread(
            target=consumer_task,
            args=(task_queue, results, lock)
        )
        t.start()
        workers.append(t)

    producer_task(image, kernel, block_size, task_queue, num_workers)

    for t in workers:
        t.join()

    final = []
    for start in sorted(results.keys()):
        final.append(results[start])

    return np.vstack(final)


def main():
    image = load_image("2.jpg")
    kernel = gaussian_kernel(size=7, sigma=1.5)

    start = time.time()
    result_single = process_single(image, kernel)
    time_single = time.time() - start
    print(f"Single-thread time: {time_single:.3f} sec")

    start = time.time()
    result_parallel = process_parallel(image, kernel, block_size=200)
    time_parallel = time.time() - start
    print(f"Multi-thread time: {time_parallel:.3f} sec")

    print("Results equal:", np.allclose(result_single, result_parallel))

    if time_parallel > 0:
        print(f"Speedup: {time_single / time_parallel:.2f}x")

    save_image(result_parallel, "output.jpg")


if __name__ == "__main__":
    main()