# cnn_digit.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class DigitCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(DigitCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = x.view(-1, 64 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def predict_digit(model, digit_img):
    """
    Input: single-channel grayscale image (any size), output: (digit, confidence)
    """
    import cv2
    import numpy as np

    if len(digit_img.shape) == 3:
        digit_img = cv2.cvtColor(digit_img, cv2.COLOR_BGR2GRAY)

    # Resize to 28x28, invert to white text on black background (EMNIST format)
    img = cv2.resize(digit_img, (28, 28), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0

    # If original is black text on white background, invert
    if np.mean(img) > 0.5:
        img = 1.0 - img

    tensor = torch.tensor(img).unsqueeze(0).unsqueeze(0)  # (1,1,28,28)

    model.eval()
    with torch.no_grad():
        output = model(tensor)
        probs = F.softmax(output, dim=1)
        conf, pred = torch.max(probs, dim=1)

    return str(pred.item()), conf.item()