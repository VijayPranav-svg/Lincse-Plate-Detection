"""
ocr.py
======
OCR module for extracting text from a detected license plate image.

Concepts Used:
    - Grayscale Conversion
    - Image Resizing (upscaling for OCR accuracy)
    - Otsu's Binarisation / Adaptive Thresholding
    - Gaussian Blur (pre-processing)
    - Morphological Operations (noise removal)
    - Tesseract OCR with custom Page Segmentation Mode

Author  : License Plate Detection System
Course  : B.Tech – Digital Image Processing
"""

import re
import cv2
import numpy as np
import pytesseract

# Point pytesseract to the Tesseract installation on Windows
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'


def extract_text(plate_image: np.ndarray) -> str:
    """
    Extracts the alphanumeric text from a cropped license plate image
    using image pre-processing and Tesseract OCR.

    Pipeline:
        1. Upscale plate image  → better OCR accuracy on small crops
        2. Convert to grayscale
        3. Denoise with Gaussian blur
        4. Binarise using Otsu's method  → foreground / background split
        5. Remove small noise with morphological opening
        6. Run Tesseract with PSM 8 (single word / plate-like string)
        7. Post-process: keep only alphanumeric characters

    Args:
        plate_image (np.ndarray): Cropped BGR image of the license plate.

    Returns:
        str: Cleaned alphanumeric plate number, e.g. "TN09AB1234".
             Returns empty string if extraction fails.
    """

    if plate_image is None or plate_image.size == 0:
        return ""

    # ------------------------------------------------------------------ #
    # STEP 1 – Upscale the cropped plate                                  #
    # Concept: Tesseract performs best on images where character height   #
    # is ≥ 30 pixels. We resize to a fixed height while preserving AR.   #
    # ------------------------------------------------------------------ #
    target_height = 100     # minimum comfortable height for Tesseract
    h, w = plate_image.shape[:2]
    if h < target_height:
        scale = target_height / h
        plate_image = cv2.resize(plate_image,
                                 (int(w * scale), target_height),
                                 interpolation=cv2.INTER_CUBIC)

    # ------------------------------------------------------------------ #
    # STEP 2 – Grayscale Conversion                                       #
    # Concept: Reduce BGR → single intensity channel to simplify          #
    # subsequent thresholding operations.                                  #
    # ------------------------------------------------------------------ #
    gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)

    # ------------------------------------------------------------------ #
    # STEP 3 – Gaussian Blur (Noise Reduction)                            #
    # Concept: Smooth image slightly to reduce salt-and-pepper noise      #
    # before binarisation, using a 3×3 Gaussian kernel.                  #
    # ------------------------------------------------------------------ #
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    # ------------------------------------------------------------------ #
    # STEP 4 – Otsu's Binarisation                                        #
    # Concept: Automatically compute an optimal global threshold by       #
    # minimising the intra-class variance of pixel intensities.           #
    # Produces a clean binary (black & white) image.                      #
    # ------------------------------------------------------------------ #
    _, binary_otsu = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Also try adaptive thresholding as an alternative
    # Concept: Computes threshold locally for each pixel neighbourhood –
    # useful when plate lighting is uneven.
    adaptive = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    # ------------------------------------------------------------------ #
    # STEP 5 – Morphological Opening (Noise Removal)                      #
    # Concept: Erosion followed by dilation removes isolated white pixels #
    # (salt noise) without significantly changing character shapes.       #
    # ------------------------------------------------------------------ #
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned_otsu = cv2.morphologyEx(binary_otsu, cv2.MORPH_OPEN, kernel)
    cleaned_adaptive = cv2.morphologyEx(adaptive, cv2.MORPH_OPEN, kernel)

    # ------------------------------------------------------------------ #
    # STEP 6 – Tesseract OCR                                              #
    # PSM 7  = single text line (good for most plates)                   #
    # PSM 8  = single word                                                #
    # PSM 13 = raw line, bypasses heuristics                             #
    # The whitelist restricts recognised characters to alphanumerics.     #
    # ------------------------------------------------------------------ #
    config = (
        "--oem 3 "          # LSTM + legacy engine (best accuracy)
        "--psm 7 "          # treat image as single line of text
        "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    )

    text_otsu = pytesseract.image_to_string(cleaned_otsu, config=config)
    text_adaptive = pytesseract.image_to_string(cleaned_adaptive, config=config)

    # ------------------------------------------------------------------ #
    # STEP 7 – Post-Processing: Clean Output Text                         #
    # Concept: Remove all non-alphanumeric characters (spaces, newlines,  #
    # special chars) that Tesseract may hallucinate.                      #
    # Pick the longer (more likely complete) result.                      #
    # ------------------------------------------------------------------ #
    cleaned_otsu_text = re.sub(r'[^A-Z0-9]', '', text_otsu.upper())
    cleaned_adaptive_text = re.sub(r'[^A-Z0-9]', '', text_adaptive.upper())

    # Return the longer of the two results
    if len(cleaned_otsu_text) >= len(cleaned_adaptive_text):
        return cleaned_otsu_text
    return cleaned_adaptive_text
