import torch.nn as nn
from torchvision import models

# CNN 모델 구현 

x = torch.randn(16, 1, 48, 48)

class CNN_S1(nn.Module):
  def __init__(self):
    super().__init__()

    # Feature Extractor
    self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
    self.bn1 = nn.BatchNorm2d(16)
    self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
    self.bn2 = nn.BatchNorm2d(32)

    # Classifier
    self.fc1 = nn.Linear(in_features=32 * 12 * 12, out_features=128)
    self.fc2 = nn.Linear(in_features=128, out_features=64)
    self.out = nn.Linear(in_features=64, out_features=8)

    # General
    self.relu = nn.ReLU()
    self.max_pool = nn.MaxPool2d(kernel_size=2)
    self.flatten = nn.Flatten()
    self.dropout = nn.Dropout(0.2)

  def forward(self, x):
    x = self.relu(self.bn1(self.conv1(x)))
    x = self.max_pool(x)
    x = self.relu(self.bn2(self.conv2(x)))
    x = self.max_pool(x)

    x = self.flatten(x)

    x = self.relu(self.fc1(x))
    x = self.dropout(x)

    x = self.relu(self.fc2(x))
    x = self.dropout(x)

    x = self.out(x)

    return x 

model = CNN_S1()
result = model(x)
print(result.shape)
