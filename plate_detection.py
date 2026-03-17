"""
plate_detection.py
==================
Core Digital Image Processing module for License Plate Detection.

NEW in this version:
    detect_plate() now also returns `steps` — a dict of intermediate
    processed images (grayscale, blurred, edges, morphology, contours)
    so the frontend can display each stage visually.

Concepts Used:
    - Grayscale Conversion
    - Gaussian Blur (noise reduction)
    - Canny Edge Detection
    - Morphological Operations (dilation, closing)
    - Contour Detection & Filtering
    - Aspect Ratio Analysis
    - Region of Interest (ROI) Extraction

Author  : License Plate Detection System
Course  : B.Tech – Digital Image Processing
"""

import cv2
import numpy as np


def detect_plate(image_path: str):
    """
    Detects a vehicle license plate using classical DIP techniques.
    Now also captures and returns each intermediate processing stage
    as a BGR image so it can be saved and displayed on the web UI.

    Pipeline:
        1. Load & resize image
        2. Grayscale conversion
        3. Gaussian blur
        4. Canny edge detection
        5. Morphological closing
        6. Contour detection
        7. Contour filtering (aspect ratio + shape)
        8. ROI extraction

    Args:
        image_path (str): Absolute path to the uploaded vehicle image.

    Returns:
        tuple:
            plate_crop  (np.ndarray | None) – Cropped plate (BGR).
            bbox        (tuple | None)      – (x, y, w, h).
            output_img  (np.ndarray)        – Annotated full image.
            steps       (dict)              – Intermediate step images:
                            "gray"      → grayscale image (BGR encoded)
                            "blurred"   → after Gaussian blur
                            "edges"     → after Canny
                            "morphology"→ after morphological closing
                            "contours"  → all contours drawn on resized img
    """

    # ------------------------------------------------------------------ #
    # STEP 1 – Load image                                                 #
    # ------------------------------------------------------------------ #
    original = cv2.imread(image_path)

    if original is None:
        raise FileNotFoundError(f"Could not read image at: {image_path}")

    output_img = original.copy()

    # ------------------------------------------------------------------ #
    # STEP 2 – Resize                                                     #
    # Concept: Normalise to fixed width so all processing is consistent   #
    # regardless of original camera resolution.                           #
    # ------------------------------------------------------------------ #
    target_width = 800
    h, w = original.shape[:2]
    scale   = target_width / w
    resized = cv2.resize(original, (target_width, int(h * scale)),
                         interpolation=cv2.INTER_AREA)

    # ------------------------------------------------------------------ #
    # STEP 3 – Grayscale Conversion                                       #
    # Concept: Collapse 3 colour channels to 1 intensity channel.        #
    # Formula: 0.299R + 0.587G + 0.114B (human luminance perception)     #
    # ------------------------------------------------------------------ #
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Convert back to BGR so it can be saved as a regular image file
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # ------------------------------------------------------------------ #
    # STEP 4 – Gaussian Blur                                              #
    # Concept: Convolve with a 5×5 Gaussian kernel (σ auto-computed).    #
    # Suppresses high-frequency noise so Canny finds real edges only.     #
    # ------------------------------------------------------------------ #
    blurred     = cv2.GaussianBlur(gray, (5, 5), 0)
    blurred_bgr = cv2.cvtColor(blurred, cv2.COLOR_GRAY2BGR)

    # ------------------------------------------------------------------ #
    # STEP 5 – Canny Edge Detection                                       #
    # Concept: Gradient-based multi-stage detector:                       #
    #   a) Sobel gradient magnitude in X and Y                            #
    #   b) Non-maximum suppression → single-pixel-wide edges             #
    #   c) Hysteresis: keep edges between thresholds 30–200              #
    # ------------------------------------------------------------------ #
    edges     = cv2.Canny(blurred, 30, 200)
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    # ------------------------------------------------------------------ #
    # STEP 6 – Morphological Closing                                      #
    # Concept: Dilation expands white regions; erosion shrinks them.      #
    # Closing (dilate then erode) bridges small breaks in plate border   #
    # so the rectangle is fully closed for contour detection.             #
    # ------------------------------------------------------------------ #
    kernel       = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed       = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    morpho_bgr   = cv2.cvtColor(closed, cv2.COLOR_GRAY2BGR)

    # ------------------------------------------------------------------ #
    # STEP 7 – Contour Detection                                          #
    # Concept: Find all closed boundary curves in the binary image.      #
    # RETR_TREE = full hierarchy | CHAIN_APPROX_SIMPLE = corner pts only #
    # ------------------------------------------------------------------ #
    contours, _ = cv2.findContours(closed.copy(),
                                   cv2.RETR_TREE,
                                   cv2.CHAIN_APPROX_SIMPLE)

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:20]

    # Draw ALL detected contours on a copy for the step visualisation
    contours_vis = resized.copy()
    cv2.drawContours(contours_vis, contours, -1, (0, 255, 255), 2)

    # ------------------------------------------------------------------ #
    # STEP 8 – Contour Filtering                                          #
    # Concept: Use geometric properties to find the plate contour.        #
    #   • approxPolyDP → simplify contour to polygon                     #
    #   • 4 vertices   → rectangular shape                               #
    #   • Aspect ratio → width/height between 2.0 and 6.0               #
    # ------------------------------------------------------------------ #
    plate_contour = None

    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approx    = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

        if len(approx) == 4:
            x, y, cw, ch = cv2.boundingRect(approx)
            if cw < 50 or ch < 10:
                continue
            aspect_ratio = cw / float(ch)
            if 2.0 <= aspect_ratio <= 6.0:
                plate_contour = approx
                # Highlight the winning contour in a different colour
                cv2.drawContours(contours_vis, [approx], -1, (0, 255, 0), 3)
                break

    # Fallback: relax shape constraint
    if plate_contour is None:
        for contour in contours:
            x, y, cw, ch = cv2.boundingRect(contour)
            if cw < 50 or ch < 10:
                continue
            aspect_ratio = cw / float(ch)
            if 1.5 <= aspect_ratio <= 7.0:
                plate_contour = contour
                cv2.drawContours(contours_vis, [contour], -1, (0, 165, 255), 3)
                break

    # ------------------------------------------------------------------ #
    # Collect all step images into a dictionary                           #
    # ------------------------------------------------------------------ #
    steps = {
        "gray":      gray_bgr,
        "blurred":   blurred_bgr,
        "edges":     edges_bgr,
        "morphology": morpho_bgr,
        "contours":  contours_vis,
    }

    if plate_contour is None:
        return None, None, output_img, steps

    # ------------------------------------------------------------------ #
    # STEP 9 – ROI Extraction                                             #
    # Map bounding box back to original resolution coordinates.           #
    # ------------------------------------------------------------------ #
    x, y, cw, ch = cv2.boundingRect(plate_contour)
    inv_scale = w / target_width
    ox = int(x * inv_scale)
    oy = int(y * inv_scale)
    ow = int(cw * inv_scale)
    oh = int(ch * inv_scale)

    bbox       = (ox, oy, ow, oh)
    plate_crop = original[oy: oy + oh, ox: ox + ow]
    output_img = draw_bounding_box(output_img, bbox)

    return plate_crop, bbox, output_img, steps


def draw_bounding_box(image: np.ndarray, bbox: tuple) -> np.ndarray:
    """
    Draws a labelled green rectangle on the image to mark the plate.

    Args:
        image (np.ndarray): BGR image to annotate.
        bbox  (tuple):      (x, y, w, h).

    Returns:
        np.ndarray: Annotated image copy.
    """
    x, y, w, h = bbox
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.putText(image, "License Plate",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2, cv2.LINE_AA)
    return image
