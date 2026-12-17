# Lung Nodule Classifier API

A web API and upload page that serve my 3D CNN lung nodule classifier. Send it a 3D CT scan of a nodule (`.nii.gz`) and it returns whether the model predicts the nodule is **benign** or **malignant**, with the probability of malignancy.

The model comes from my [lung nodule classification project](https://github.com/braylonhbrown72/lung-nodule-classifier), built during an NSF-funded research internship. This project takes it out of a Jupyter notebook and makes it usable by any app or webpage.

![Upload page showing a malignant prediction](demo.png)

## How it works

```
Upload page (index.html)  →  FastAPI (main.py)  →  Model (model.py)  →  prediction
```

1. **Upload page:** a simple webpage where you choose a scan and click Classify.
2. **API:** FastAPI receives the file, checks that it's a `.nii.gz`, and saves it to a temporary file.
3. **Model:** the scan goes through the same preprocessing used in training (normalize to [0, 1], resize to 48×48×48), then through the trained 3D CNN.
4. **Result:** the API returns the prediction as JSON. A nodule is called malignant if its probability is at or above the tuned threshold of 0.7.

The model loads once when the server starts, so each prediction is fast. Bad uploads return clear error messages, and temporary files are always cleaned up.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/` | The upload webpage |
| GET | `/health` | Checks that the API is running |
| POST | `/predict` | Upload a `.nii.gz` scan, get a prediction |
| GET | `/docs` | Interactive API docs (built into FastAPI) |

Example response from `/predict`:

```json
{
  "filename": "LIDC-IDRI-0059_0.nii.gz",
  "prediction": "malignant",
  "probability_malignant": 0.9
}
```

## Run it locally

```
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open `http://127.0.0.1:8000` for the upload page, or `http://127.0.0.1:8000/docs` to test the API directly.

To check the model without the API:

```
python test_predict.py path/to/scan.nii.gz
```

## Files

```
main.py                   # The API: routes, file handling, error handling
model.py                  # Model architecture, preprocessing, and predict()
static/index.html         # The upload webpage
test_predict.py           # Runs one prediction without the API
nodule_cnn_3D_best.pth    # Trained model weights
requirements.txt          # Python packages
```

## Tech

Python · FastAPI · Uvicorn · PyTorch · NumPy · SciPy · NiBabel · HTML/CSS/JavaScript

## Notes

- The model was trained on the public [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) dataset. Scans are not included in this repo.
- It reaches about 93% accuracy on held-out test data, so it will sometimes be wrong.
- **This is a research demo, not a medical tool.** It should not be used for diagnosis.
- Built with help from AI coding tools.
