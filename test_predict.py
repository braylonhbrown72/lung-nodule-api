"""
test_predict.py
Step 1 check: load the model and predict on one scan, with no API yet.

Run it from this folder:
    python test_predict.py path/to/scan.nii.gz
"""

import sys
from model import load_model, predict

model = load_model("nodule_cnn_3D_best.pth")
print("Model loaded")

result = predict(model, sys.argv[1])
print(result)
