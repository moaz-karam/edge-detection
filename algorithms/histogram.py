import cv2
import algorithms.canny as canny
import matplotlib.pyplot as plt


def edge_detect(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    equalized = cv2.equalizeHist(gray)
    blurred = cv2.GaussianBlur(equalized, (5, 5), 1.4)
    return canny.edge_detect(equalized, 100, 200)
