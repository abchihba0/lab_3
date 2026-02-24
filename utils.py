import numpy as np
from PIL import Image


def load_image(path):
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.float64)


def save_image(array, path):
    array = np.clip(array, 0, 255)
    img = Image.fromarray(array.astype("uint8"))
    img.save(path)