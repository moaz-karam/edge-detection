import cv2
import numpy as np
import algorithms.canny as canny


def _equalize(gray):
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = hist.cumsum()
    nonzero = cdf[cdf > 0]
    cdf_min = nonzero[0]
    total = gray.size

    if total == cdf_min:
        return gray.copy()

    lut = np.round((cdf - cdf_min) / (total - cdf_min) * 255)
    lut = np.clip(lut, 0, 255).astype(np.uint8)

    return lut[gray]


def edge_detect(image, min_thre=100, max_thre=200):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    equalized = _equalize(gray)

    return canny.edge_detect(equalized, min_thre, max_thre)