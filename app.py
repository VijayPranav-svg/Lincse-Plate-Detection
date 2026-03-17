"""
app.py
======
Main Flask web server — updated with two new features:

  1. Image Quality Warning  (uses image_quality.py)
     Checks blur, brightness, contrast, resolution BEFORE detection.
     Warns the user but still allows processing to continue.

  2. Intermediate DIP Steps  (returned by detect_plate())
     Saves grayscale / blurred / edges / morphology / contours images
     to static/results/ and passes their URLs to the template.

Routes:
    GET  /         –  Upload page
    POST /detect   –  Detection + OCR + quality check + step images
    GET  /history  –  Detection history log

Author  : License Plate Detection System
Course  : B.Tech – Digital Image Processing
"""

import os
import csv
import time
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash

from plate_detection import detect_plate
from ocr import extract_text
from image_quality import check_image_quality
from utils import allowed_file, generate_unique_filename, save_image, ensure_dirs

# ------------------------------------------------------------------ #
# App Setup                                                           #
# ------------------------------------------------------------------ #
app = Flask(__name__,
            template_folder=os.path.join(os.path.dirname(__file__), 'templates'))

app.secret_key = "lp_detection_secret_key_2024"

BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "static", "results")
HISTORY_CSV   = os.path.join(BASE_DIR, "history.csv")

ensure_dirs(UPLOAD_FOLDER, RESULT_FOLDER)

app.config["UPLOAD_FOLDER"]        = UPLOAD_FOLDER
app.config["RESULT_FOLDER"]        = RESULT_FOLDER
app.config["MAX_CONTENT_LENGTH"]   = 16 * 1024 * 1024


# ------------------------------------------------------------------ #
# CSV History Helpers                                                 #
# ------------------------------------------------------------------ #

def append_history(filename, plate_text, timing, detected):
    """Appends one row to history.csv."""
    file_exists = os.path.isfile(HISTORY_CSV)
    with open(HISTORY_CSV, "a", newline="", encoding="utf-8") as f:
        fieldnames = ["timestamp", "filename", "plate_number",
                      "detected", "detection_ms", "ocr_ms", "total_ms"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "timestamp":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "filename":     filename,
            "plate_number": plate_text or "N/A",
            "detected":     "Yes" if detected else "No",
            "detection_ms": timing.get("detection_ms", 0),
            "ocr_ms":       timing.get("ocr_ms", 0),
            "total_ms":     timing.get("total_ms", 0),
        })


def read_history():
    """Returns all history rows, newest first."""
    if not os.path.isfile(HISTORY_CSV):
        return []
    with open(HISTORY_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return list(reversed(rows))


# ------------------------------------------------------------------ #
# ROUTE 1 – Home                                                      #
# ------------------------------------------------------------------ #
@app.route("/")
def index():
    return render_template("index.html")


# ------------------------------------------------------------------ #
# ROUTE 2 – Detect                                                    #
# ------------------------------------------------------------------ #
@app.route("/detect", methods=["POST"])
def detect():
    """
    Full pipeline:
        1. Validate file
        2. Save upload
        3. IMAGE QUALITY CHECK  ← NEW
        4. detect_plate()  →  plate crop + bbox + annotated + step images
        5. Save all step images  ← NEW
        6. extract_text()
        7. Log to CSV
        8. Render results
    """

    t_total_start = time.time()

    # ---- Validate ------------------------------------------------- #
    if "image" not in request.files:
        flash("No file part in the request.", "error")
        return redirect(url_for("index"))

    file = request.files["image"]

    if file.filename == "":
        flash("No file selected.", "error")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Invalid file type. Please upload JPG, PNG, or BMP.", "error")
        return redirect(url_for("index"))

    original_filename = file.filename

    # ---- Save upload ---------------------------------------------- #
    ext          = file.filename.rsplit(".", 1)[1].lower()
    unique_name  = generate_unique_filename(ext)
    upload_path  = os.path.join(UPLOAD_FOLDER, unique_name)
    file.save(upload_path)
    uploaded_img_url = f"uploads/{unique_name}"

    # ---------------------------------------------------------------- #
    # FEATURE 2 – Image Quality Check                                  #
    # Run BEFORE detection so user gets immediate feedback.            #
    # We still continue with detection even if warnings exist.         #
    # ---------------------------------------------------------------- #
    quality = check_image_quality(upload_path)
    quality_warnings = quality.get("warnings", [])
    quality_metrics  = quality.get("metrics", {})

    # ---- Detection (TIMED) ---------------------------------------- #
    t0 = time.time()
    try:
        plate_crop, bbox, annotated_img, steps = detect_plate(upload_path)
    except Exception as exc:
        flash(f"Processing error: {str(exc)}", "error")
        return redirect(url_for("index"))
    detection_ms = round((time.time() - t0) * 1000)

    # ---------------------------------------------------------------- #
    # FEATURE 1 – Save Intermediate DIP Step Images                    #
    # Each step image (gray, blurred, edges, morphology, contours)     #
    # is saved to static/results/ and its URL passed to the template.  #
    # ---------------------------------------------------------------- #
    step_urls = {}
    step_labels = {
        "gray":       "Step 1 · Grayscale Conversion",
        "blurred":    "Step 2 · Gaussian Blur",
        "edges":      "Step 3 · Canny Edge Detection",
        "morphology": "Step 4 · Morphological Closing",
        "contours":   "Step 5 · Contour Detection",
    }

    for step_key, step_img in steps.items():
        step_filename = f"step_{step_key}_{unique_name}"
        step_path     = os.path.join(RESULT_FOLDER, step_filename)
        save_image(step_path, step_img)
        step_urls[step_key] = {
            "url":   f"results/{step_filename}",
            "label": step_labels.get(step_key, step_key),
        }

    # ---- No plate found ------------------------------------------- #
    if plate_crop is None or bbox is None:
        total_ms = round((time.time() - t_total_start) * 1000)
        timing   = {"detection_ms": detection_ms, "ocr_ms": 0, "total_ms": total_ms}
        append_history(original_filename, "", timing, detected=False)
        return render_template(
            "index.html",
            uploaded_img     = uploaded_img_url,
            error_msg        = "License plate not detected. Please try another image.",
            timing           = timing,
            quality_warnings = quality_warnings,
            quality_metrics  = quality_metrics,
            step_urls        = step_urls,
        )

    # ---- Save annotated & crop ------------------------------------ #
    annotated_name = f"annotated_{unique_name}"
    save_image(os.path.join(RESULT_FOLDER, annotated_name), annotated_img)
    annotated_img_url = f"results/{annotated_name}"

    crop_name = f"crop_{unique_name}"
    save_image(os.path.join(RESULT_FOLDER, crop_name), plate_crop)
    crop_img_url = f"results/{crop_name}"

    # ---- OCR (TIMED) ---------------------------------------------- #
    t0         = time.time()
    plate_text = extract_text(plate_crop)
    ocr_ms     = round((time.time() - t0) * 1000)

    if not plate_text:
        plate_text = None

    # ---- Timing & history ----------------------------------------- #
    total_ms = round((time.time() - t_total_start) * 1000)
    timing   = {"detection_ms": detection_ms, "ocr_ms": ocr_ms, "total_ms": total_ms}
    append_history(original_filename, plate_text or "", timing, detected=True)

    # ---- Render --------------------------------------------------- #
    return render_template(
        "index.html",
        uploaded_img     = uploaded_img_url,
        annotated_img    = annotated_img_url,
        crop_img         = crop_img_url,
        plate_text       = plate_text,
        bbox             = bbox,
        timing           = timing,
        quality_warnings = quality_warnings,
        quality_metrics  = quality_metrics,
        step_urls        = step_urls,
    )


# ------------------------------------------------------------------ #
# ROUTE 3 – History                                                   #
# ------------------------------------------------------------------ #
@app.route("/history")
def history():
    rows = read_history()
    return render_template("history.html", rows=rows)


# ------------------------------------------------------------------ #
# Error Handlers                                                      #
# ------------------------------------------------------------------ #
@app.errorhandler(413)
def file_too_large(error):
    flash("File too large. Max 16 MB.", "error")
    return redirect(url_for("index"))


# ------------------------------------------------------------------ #
# Entry Point                                                         #
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    print("=" * 55)
    print("  License Plate Detection System")
    print("  Home    →  http://127.0.0.1:5000")
    print("  History →  http://127.0.0.1:5000/history")
    print("=" * 55)
    app.run(debug=True, host="0.0.0.0", port=5000)
