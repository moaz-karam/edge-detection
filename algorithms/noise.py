import cv2
import numpy as np


def add_salt_and_pepper(image, amount=0.02):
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


def remove_noise(image):
    return cv2.medianBlur(image, 5)


def edge_detect(image):
    noisy = add_salt_and_pepper(image)

    denoised = remove_noise(noisy)

    gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)

    edges = cv2.Canny(blurred, 100, 200)

    return edges
