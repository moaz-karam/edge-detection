import cv2
import numpy as np
import algorithms.canny as canny


def _add_salt_and_pepper(image, amount=0.02):
    noisy = image.copy()
    h, w = noisy.shape[:2]
    count = int(amount * h * w)
    rng = np.random.default_rng()

    ys = rng.integers(0, h, count)
    xs = rng.integers(0, w, count)
    half = count // 2
    noisy[ys[:half], xs[:half]] = 0
    noisy[ys[half:], xs[half:]] = 255
    return noisy


def edge_detect(image):
    noisy = _add_salt_and_pepper(image)
    denoised = cv2.medianBlur(noisy, 5)

    gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY) if denoised.ndim == 3 else denoised
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)
    return canny.edge_detect(gray, 100, 200)
