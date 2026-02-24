import numpy as np


def gaussian_kernel(size=5, sigma=1.0):
    ax = np.linspace(-(size // 2), size // 2, size)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / np.sum(kernel)


def apply_kernel_block(image, kernel, start_row, end_row):
    h, w, c = image.shape
    k = kernel.shape[0] // 2
    output = np.zeros((end_row - start_row, w, c), dtype=np.float64)

    start_idx = max(k, start_row)
    end_idx = min(end_row, h - k)

    for i in range(start_idx, end_idx):
        for j in range(k, w - k):
            for ch in range(c):
                region = image[i - k:i + k + 1, j - k:j + k + 1, ch]
                output[i - start_row, j, ch] = np.sum(region * kernel)

    return output