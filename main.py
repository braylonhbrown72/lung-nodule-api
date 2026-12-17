"""
main.py
The web API. It loads the model once when the server starts,
then answers requests:

  GET  /         -> the upload webpage
  GET  /health   -> quick check that the API is running
  POST /predict  -> upload a .nii.gz CT scan, get back a prediction

Run it with:
    uvicorn main:app --reload
"""

import os
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from model import load_model, predict

app = FastAPI(title="Lung Nodule Classifier API")

# Serve files in the static folder (like the sample scans) at /static/...
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load the trained model once, when the server starts (not on every request)
model = load_model("nodule_cnn_3D_best.pth")


@app.get("/")
def home():
    # Serve the upload webpage
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    return {"status": "running", "message": "Send a .nii.gz scan to POST /predict"}


@app.post("/predict")
async def predict_scan(file: UploadFile = File(...)):
    # Only accept .nii.gz files
    if not file.filename.endswith(".nii.gz"):
        raise HTTPException(status_code=400, detail="Please upload a .nii.gz file")

    # Save the upload to a temporary file so nibabel can read it
    contents = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        result = predict(model, tmp_path)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read this file as a CT scan")
    finally:
        os.remove(tmp_path)  # clean up the temporary file

    return {"filename": file.filename, **result}
