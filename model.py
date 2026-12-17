"""
model.py
Everything needed to turn a CT scan file into a prediction:
the model's architecture, the preprocessing, and a predict() function.

The architecture and preprocessing are copied from the training notebook.
They have to match exactly, or the saved weights won't load correctly.
"""

import numpy as np
import nibabel as nib
import scipy.ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F

VOL_SIZE = 48        # each scan is resized to 48 x 48 x 48, same as in training
THRESHOLD = 0.7      # tuned threshold: malignant if probability >= 0.7


# ---------- The model (same as the notebook) ----------

class ResBlock3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm3d(channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class CNN3D(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv3d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm3d(32)
        self.res1 = ResBlock3D(32)
        self.conv2 = nn.Conv3d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm3d(64)
        self.res2 = ResBlock3D(64)
        self.conv3 = nn.Conv3d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm3d(128)
        self.res3 = ResBlock3D(128)
        self.conv4 = nn.Conv3d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm3d(256)
        self.res4 = ResBlock3D(256)
        self.pool = nn.MaxPool3d(2, 2)
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.drop = nn.Dropout(0.6)
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x)))); x = self.res1(x)
        x = self.pool(F.relu(self.bn2(self.conv2(x)))); x = self.res2(x)
        x = self.pool(F.relu(self.bn3(self.conv3(x)))); x = self.res3(x)
        x = self.pool(F.relu(self.bn4(self.conv4(x)))); x = self.res4(x)
        x = self.gap(x).view(x.size(0), -1)
        x = F.relu(self.fc1(x)); x = self.drop(x)
        return self.fc2(x)


# ---------- Loading the trained model ----------

def load_model(weights_path):
    """Build the model and load the trained weights from the .pth file."""
    model = CNN3D()
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()  # evaluation mode: turns off dropout
    return model


# ---------- Preprocessing (same as the notebook) ----------

def preprocess(vol):
    """Normalize to [0, 1] and resize to 48 x 48 x 48, exactly like training."""
    vol = vol.astype(np.float32)
    vmin, vmax = vol.min(), vol.max()
    if vmax > vmin:
        vol = (vol - vmin) / (vmax - vmin)
    else:
        vol = np.zeros_like(vol)
    factors = [VOL_SIZE / s for s in vol.shape]
    return scipy.ndimage.zoom(vol, factors, order=1)


# ---------- Making a prediction ----------

def predict(model, nii_path):
    """Read a .nii.gz scan and return the model's prediction."""
    vol = nib.load(nii_path).get_fdata()
    vol = preprocess(vol)
    x = torch.tensor(vol[np.newaxis, np.newaxis, ...], dtype=torch.float32)  # shape (1, 1, 48, 48, 48)

    with torch.no_grad():
        outputs = model(x)
        prob_malignant = F.softmax(outputs, dim=1)[0, 1].item()

    label = "malignant" if prob_malignant >= THRESHOLD else "benign"
    return {"prediction": label, "probability_malignant": round(prob_malignant, 4)}
