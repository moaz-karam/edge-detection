import cv2
import numpy as np

def _sobel(image):
    Kx = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float64)
    Ky = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ], dtype=np.float64)

    Gx = cv2.filter2D(image, cv2.CV_64F, Kx)
    Gy = cv2.filter2D(image, cv2.CV_64F, Ky)

    magnitude = np.sqrt(Gx ** 2 + Gy ** 2)
    direction = np.rad2deg(np.arctan2(Gy, Gx)) % 180
    
    return magnitude, direction

def _nms(magnitude, direction):
    y_num, x_num = magnitude.shape
    out = magnitude.copy()

    def in_range(j, i):
        return (
            i < x_num and i >= 0 and
            j < y_num and j >= 0
        )


    def get_comp_pixels(j, i, direction):
        if direction < 22.5 or direction >= 157.5:
            return ((i + 1, j), (i - 1, j))
        elif direction < 67.5:
            return ((i + 1, j + 1), (i - 1, j - 1))
        elif direction < 112.5:
            return ((i, j + 1), (i, j - 1))
        else:
            return ((i - 1, j + 1), (i + 1, j - 1))
    
    for y in range(y_num):
        for x in range(x_num):
            current_direction = direction[y, x]
            current_pixel = magnitude[y, x]
            n1, n2 = get_comp_pixels(y, x, current_direction)
            keep = True
            if in_range(n1[1], n1[0]):
                keep = current_pixel >= magnitude[n1[1], n1[0]]
            if in_range(n2[1], n2[0]):
                keep = current_pixel >= magnitude[n2[1], n2[0]] and keep

            if not keep:
                out[y, x] = 0
    return out

def upgrade_weak(strong, weak):
    y_num, x_num = strong.shape
    stack = list(zip(*np.nonzero(strong)))


    def in_range(j, i):
        return (
            i < x_num and i >= 0 and
            j < y_num and j >= 0
        )
        
    while stack:
        y, x = stack.pop()

        for i in range(-1, 2, 1):
            for j in range(-1, 2, 1):
                x_coord = x + j
                y_coord = y + i
                if in_range(y_coord, x_coord) and weak[y_coord, x_coord]:
                    strong[y_coord, x_coord] = True
                    stack.append((y_coord, x_coord))
                    weak[y_coord, x_coord] = False

    
    return strong


def edge_detect(image, min_thre=10, max_thre=70):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    sigma = 1.4
    blurred_image = cv2.GaussianBlur(gray, (5, 5), sigma)
    magnitude, direction = _sobel(blurred_image)
    # magnitude_nms = magnitude
    magnitude_nms = _nms(magnitude, direction)

    strong = magnitude_nms >= max_thre
    weak = (min_thre <= magnitude_nms) & (magnitude_nms < max_thre)
    edges = upgrade_weak(strong, weak)

    return gray * edges
