from pathlib import Path

import os
import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import seaborn as sns

#input_shape = (2, 290, 290)

class SimpleCNN(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

        self.conv1 = nn.Conv2d(2, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)

        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            dummy = self.pool(torch.relu(self.conv1(dummy)))
            dummy = self.pool(torch.relu(self.conv2(dummy)))
            dummy = self.pool(torch.relu(self.conv3(dummy)))
            fc_size = dummy.numel()

        self.fc1 = nn.Linear(fc_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc_out = nn.Linear(32, 1)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        x = self.dropout(x)
        return torch.sigmoid(self.fc_out(x))

def run_inference(any_file, pca_file):
    mask_img = tifffile.imread(any_file).astype(np.float32)
    pca_img = tifffile.imread(pca_file).astype(np.float32)
    input_shape = (2, 290, 290)
    model = SimpleCNN(input_shape)
    model.load_state_dict(torch.load("./model.pth", weights_only=True))
    model.eval()

    combined = np.stack([mask_img, pca_img], axis=0)  # (2, H, W)
    data = [combined]

    X = np.array(data, dtype=np.float32)

    image = torch.tensor(X)
    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output.data, 1)
        return predicted.item()