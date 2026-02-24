def producer_task(image, kernel, block_size, task_queue, num_workers):
    height = image.shape[0]

    for start in range(0, height, block_size):
        end = min(start + block_size, height)
        task_queue.put((start, end, image, kernel))

    for _ in range(num_workers):
        task_queue.put(None)