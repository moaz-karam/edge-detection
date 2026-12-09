import cv2


def edge_detect(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    fine = cv2.GaussianBlur(gray, (0, 0), 1.0)
    coarse = cv2.GaussianBlur(gray, (0, 0), 3.0)
    dog = cv2.absdiff(fine, coarse)
    return cv2.normalize(dog, None, 0, 255, cv2.NORM_MINMAX)
