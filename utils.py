"""
utils.py
========
Helper / utility functions shared across the application.

Responsibilities:
    - Saving images to disk
    - Drawing bounding boxes
    - Allowed file extension validation
    - Generating unique filenames

Author  : License Plate Detection System
Course  : B.Tech – Digital Image Processing
"""

import os
import uuid
import cv2
import numpy as np


# ------------------------------------------------------------------ #
# Constants                                                           #
# ------------------------------------------------------------------ #
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}


def allowed_file(filename: str) -> bool:
    """
    Checks whether the uploaded filename has an allowed image extension.

    Args:
        filename (str): Original filename from the upload form.

    Returns:
        bool: True if the extension is in ALLOWED_EXTENSIONS, else False.
    """
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def generate_unique_filename(extension: str = "jpg") -> str:
    """
    Generates a UUID-based unique filename to avoid file name collisions
    in the uploads/results directories.

    Args:
        extension (str): File extension without the dot. Default: 'jpg'.

    Returns:
        str: Unique filename, e.g. '3f2a1b4c.jpg'.
    """
    return f"{uuid.uuid4().hex}.{extension}"


def save_image(save_path: str, image: np.ndarray) -> bool:
    """
    Saves an OpenCV (BGR) image to the specified path.

    Args:
        save_path (str):    Absolute or relative path where image is saved.
        image (np.ndarray): BGR image array to save.

    Returns:
        bool: True if saved successfully, False otherwise.
    """
    try:
        success = cv2.imwrite(save_path, image)
        return success
    except Exception as exc:
        print(f"[utils] Error saving image to {save_path}: {exc}")
        return False


def draw_bounding_box(image: np.ndarray, bbox: tuple,
                      color: tuple = (0, 255, 0),
                      thickness: int = 3) -> np.ndarray:
    """
    Draws a labelled rectangle on the image to highlight the plate region.

    Concept: A bounding box is the smallest axis-aligned rectangle that
    encloses the detected region. It is described by (x, y, w, h) where
    (x, y) is the top-left corner.

    Args:
        image     (np.ndarray): BGR image to annotate (modified in-place copy).
        bbox      (tuple):      (x, y, width, height) of the bounding box.
        color     (tuple):      BGR colour for the rectangle. Default: green.
        thickness (int):        Line thickness in pixels.

    Returns:
        np.ndarray: Annotated image (new copy, original unchanged).
    """
    annotated = image.copy()
    x, y, w, h = bbox

    # Draw rectangle around the detected plate
    cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)

    # Add a filled label background for readability
    label = "License Plate"
    (text_w, text_h), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
    )
    label_y = max(y - 10, text_h + 10)

    cv2.rectangle(annotated,
                  (x, label_y - text_h - baseline),
                  (x + text_w, label_y + baseline),
                  color, cv2.FILLED)

    cv2.putText(annotated, label,
                (x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 0), 2, cv2.LINE_AA)

    return annotated


def ensure_dirs(*paths: str) -> None:
    """
    Creates directories if they do not already exist.

    Args:
        *paths (str): One or more directory paths to create.
    """
    for path in paths:
        os.makedirs(path, exist_ok=True)


def resize_for_display(image: np.ndarray, max_width: int = 600) -> np.ndarray:
    """
    Resizes an image so its width does not exceed max_width, preserving
    the aspect ratio. Used before saving result images for web display.

    Concept: Bilinear interpolation (cv2.INTER_AREA) averages pixel
    neighbourhoods to produce smooth downsampled images.

    Args:
        image     (np.ndarray): Input BGR image.
        max_width (int):        Maximum allowed width in pixels.

    Returns:
        np.ndarray: Resized image.
    """
    h, w = image.shape[:2]
    if w <= max_width:
        return image
    scale = max_width / w
    new_size = (max_width, int(h * scale))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
