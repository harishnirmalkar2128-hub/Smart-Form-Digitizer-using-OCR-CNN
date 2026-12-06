# preprocess.py
import cv2
import numpy as np

def deskew(image):
    """
    Binarize and calculate skew angle using minAreaRect, then rotate to correct.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) == 0:
        return image

    angle = cv2.minAreaRect(coords)[-1]
    # OpenCV returns [-90, 0), convert to intuitive angle
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    (h, w) = gray.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image, M, (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


def remove_table_lines(binary_image):
    """
    Extract horizontal and vertical lines from binary image (white text on black background)
    using morphology, then subtract.
    """
    # binary_image: white foreground on black background
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    horizontal_lines = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)

    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    vertical_lines = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, vertical_kernel, iterations=2)

    table_lines = cv2.addWeighted(horizontal_lines, 0.5, vertical_lines, 0.5, 0)
    cleaned = cv2.subtract(binary_image, table_lines)
    return cleaned


def binarize(image):
    """Adaptive binarization, white text on black background for subsequent morphology."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 2
    )
    return binary


def full_preprocess(image):
    """
    Complete preprocessing: deskew -> binarize -> remove table lines.
    Returns cleaned binary image (white text on black background).
    """
    corrected = deskew(image)
    binary = binarize(corrected)
    cleaned = remove_table_lines(binary)
    return cleaned, corrected