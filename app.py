from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import easyocr
import numpy as np
import cv2
import time
from ultralytics import YOLO

# ── Load model & OCR once at startup ─────────────────────
app    = FastAPI(title="Resume Section Detector API")
model  = YOLO("weights/best.pt")
reader = easyocr.Reader(['en', 'fr'], gpu=False)  # change gpu=True if you have GPU

# ── Health check ──────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "online", "model": "YOLOv8 Resume Detector"}

@app.get("/health")
def health():
    return {"status": "ok"}

# ── Main predict endpoint ─────────────────────────────────
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    start = time.time()

    # ── 1. Read uploaded image ────────────────────────────
    contents = await file.read()
    np_arr   = np.frombuffer(contents, np.uint8)
    img      = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        return JSONResponse({"error": "Invalid image"}, status_code=400)

    # ── 2. YOLO detection ─────────────────────────────────
    results    = model.predict(img, verbose=False)
    detections = []

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf  = float(box.conf[0])
        label = model.names[int(box.cls[0])]

        # ── 3. Crop detected region ───────────────────────
        cropped = img[y1:y2, x1:x2]

        # ── 4. OCR on cropped region ──────────────────────
        ocr_results = reader.readtext(cropped, detail=0, paragraph=True)
        text        = "\n".join(ocr_results).strip()

        detections.append({
            "label"      : label,
            "confidence" : round(conf, 3),
            "bbox"       : [x1, y1, x2, y2],
            "text"       : text
        })

    # ── 5. Sort by vertical position (top → bottom) ──────
    detections.sort(key=lambda d: d["bbox"][1])

    elapsed = round((time.time() - start) * 1000, 2)

    return {
        "filename"           : file.filename,
        "total_sections"     : len(detections),
        "processing_time_ms" : elapsed,
        "detections"         : detections
    }
