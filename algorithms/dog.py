import cv2
import numpy as np

def compute_dog(
    image: np.ndarray,
    sigma1: float = 1.0,
    sigma2: float = 2.0,
    threshold: float = 10.0,
):
    
    if sigma1 >= sigma2:
        raise ValueError("sigma1 must be < sigma2")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray_f = gray.astype(np.float32)

   
    g1 = cv2.GaussianBlur(gray_f, (0, 0), sigma1)
    g2 = cv2.GaussianBlur(gray_f, (0, 0), sigma2)

    dog_raw = g1 - g2

    edges = ((np.abs(dog_raw) >= threshold) * 255).astype(np.uint8)
    dog_vis = cv2.normalize(dog_raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return dog_raw, dog_vis, edges

def zero_crossing_edges(dog, threshold: float = 1.0):

    h, w = dog.shape
    edges = np.zeros((h, w), dtype=bool)

    
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:

        ya, yb = slice(0, h - dy), slice(dy, h)
        if dx >= 0:
            xa, xb = slice(0, w - dx), slice(dx, w)
        else:
            xa, xb = slice(-dx, w), slice(0, w + dx)

        a, b = dog[ya, xa], dog[yb, xb]

        crossing = (a * b < 0) & (np.abs(a - b) >= threshold)

        mark_a = crossing & (np.abs(a) <= np.abs(b))
        mark_b = crossing & ~mark_a

        edges[ya, xa] |= mark_a
        edges[yb, xb] |= mark_b

    return (edges * 255).astype(np.uint8)


def dog_edges(image, sigma1=1.0, sigma2=1.6, thr_abs=10.0, thr_zc_ratio=0.05):
    # دي انا عملتها عشان لو هتغيرو مثلا ونعرض ال تلت صور غير كده خليتا ف الاساس  ZC

    dog_raw, dog_vis, edges_thr = compute_dog(image, sigma1, sigma2, thr_abs)
    edges_zc = zero_crossing_edges(dog_raw, threshold=thr_zc_ratio * np.abs(dog_raw).max())
    return dog_vis, edges_thr, edges_zc

def edge_detect(image: np.ndarray, sigma1: float = 1.0, sigma2: float = 2):
    dog_raw, _, _ = compute_dog(image, sigma1, sigma2)
    return zero_crossing_edges(dog_raw, threshold=0.05 * np.abs(dog_raw).max())
