from gaussian import apply_kernel_block


def consumer_task(task_queue, results, lock):
    while True:
        task = task_queue.get()
        if task is None:
            break

        start, end, image, kernel = task
        processed = apply_kernel_block(image, kernel, start, end)
        with lock:
            results[start] = processed