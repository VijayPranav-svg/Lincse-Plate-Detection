"""
image_quality.py
================
Image Quality Analysis module — checks whether an uploaded image is
suitable for license plate detection BEFORE running the full pipeline.

Concepts Used:
    - Histogram Analysis        → detect brightness / contrast issues
    - Laplacian Variance        → measure image sharpness / blur
    - Image Resolution Check    → minimum pixel dimensions

Why this matters (viva explanation):
    Poor quality images cause false negatives in edge detection and OCR.
    By analysing quality first, we give the user actionable feedback
    instead of silently failing.

Author  : License Plate Detection System
Course  : B.Tech – Digital Image Processing
"""

import cv2
import numpy as np


# ------------------------------------------------------------------ #
# Thresholds (tunable constants)                                      #
# ------------------------------------------------------------------ #

# Laplacian variance below this value = too blurry
BLUR_THRESHOLD = 80.0

# Mean pixel brightness below this = too dark
DARK_THRESHOLD = 50.0

# Mean pixel brightness above this = too bright / overexposed
BRIGHT_THRESHOLD = 210.0

# Minimum image dimensions (width × height) in pixels
MIN_WIDTH  = 200
MIN_HEIGHT = 150


def check_image_quality(image_path: str) -> dict:
    """
    Analyses an image file and returns quality metrics + warning messages.

    Checks performed:
        1. Resolution check    – is the image large enough?
        2. Blur detection      – Laplacian variance method
        3. Brightness check    – mean intensity of grayscale histogram
        4. Contrast check      – standard deviation of pixel intensities

    Args:
        image_path (str): Absolute path to the uploaded image.

    Returns:
        dict with keys:
            passed      (bool)        – True if all checks pass
            warnings    (list[str])   – Human-readable warning messages
            metrics     (dict)        – Raw numeric values for display
                blur_score  (float)   – Higher = sharper
                brightness  (float)   – 0–255 mean intensity
                contrast    (float)   – Std deviation of intensities
                width       (int)
                height      (int)
    """

    image = cv2.imread(image_path)
    if image is None:
        return {
            "passed":   False,
            "warnings": ["Could not read the image file."],
            "metrics":  {}
        }

    warnings = []

    # ------------------------------------------------------------------ #
    # CHECK 1 – Resolution                                                #
    # Concept: Very small images have too few pixels for reliable edge    #
    # detection and OCR character recognition.                            #
    # ------------------------------------------------------------------ #
    h, w = image.shape[:2]
    if w < MIN_WIDTH or h < MIN_HEIGHT:
        warnings.append(
            f"Image resolution is too low ({w}×{h} px). "
            f"Minimum recommended: {MIN_WIDTH}×{MIN_HEIGHT} px."
        )

    # Convert to grayscale for remaining checks
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # ------------------------------------------------------------------ #
    # CHECK 2 – Blur Detection (Laplacian Variance)                       #
    # Concept: The Laplacian operator computes the second derivative of   #
    # the image. Sharp images have high-frequency edges → high variance   #
    # in the Laplacian response. Blurry images suppress edges → low       #
    # variance. Threshold empirically set at 80.                          #
    # ------------------------------------------------------------------ #
    laplacian     = cv2.Laplacian(gray, cv2.CV_64F)
    blur_score    = laplacian.var()

    if blur_score < BLUR_THRESHOLD:
        warnings.append(
            f"Image appears blurry (sharpness score: {blur_score:.1f}). "
            "A clearer, sharper photo will improve detection accuracy."
        )

    # ------------------------------------------------------------------ #
    # CHECK 3 – Brightness (Histogram Mean)                               #
    # Concept: Compute the mean pixel intensity of the grayscale image.   #
    # Values near 0 = very dark (underexposed).                           #
    # Values near 255 = very bright (overexposed).                        #
    # Both extremes reduce contrast needed for edge detection.            #
    # ------------------------------------------------------------------ #
    brightness = float(np.mean(gray))

    if brightness < DARK_THRESHOLD:
        warnings.append(
            f"Image is too dark (brightness: {brightness:.1f}/255). "
            "Try a better-lit photo or increase exposure."
        )
    elif brightness > BRIGHT_THRESHOLD:
        warnings.append(
            f"Image is overexposed (brightness: {brightness:.1f}/255). "
            "Reduce glare or use a photo taken in softer light."
        )

    # ------------------------------------------------------------------ #
    # CHECK 4 – Contrast (Standard Deviation)                             #
    # Concept: Standard deviation of pixel intensities measures how       #
    # spread out the tonal range is. Low std dev = flat, low-contrast     #
    # image where plate characters won't stand out from background.       #
    # ------------------------------------------------------------------ #
    contrast = float(np.std(gray))

    if contrast < 20.0:
        warnings.append(
            f"Image has very low contrast (std dev: {contrast:.1f}). "
            "A higher-contrast image will improve plate detection."
        )

    return {
        "passed":   len(warnings) == 0,
        "warnings": warnings,
        "metrics": {
            "blur_score": round(blur_score, 1),
            "brightness": round(brightness, 1),
            "contrast":   round(contrast, 1),
            "width":      w,
            "height":     h,
        }
    }
