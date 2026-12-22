import torch
import torch.nn as nn


class SketchCNN(nn.Module):

    def __init__(self, num_classes=15):

        super(SketchCNN, self).__init__()

        # First convolutional block
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=3
        )

        self.relu1 = nn.ReLU()

        self.pool1 = nn.MaxPool2d(
            kernel_size=2
        )

        # Second convolutional block
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3
        )

        self.relu2 = nn.ReLU()

        self.pool2 = nn.MaxPool2d(
            kernel_size=2
        )

        # Third convolutional block
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=3
        )

        self.relu3 = nn.ReLU()

        # Classification layers
        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(
            1152,
            256
        )

        self.relu4 = nn.ReLU()

        self.dropout = nn.Dropout(0.5)

        self.fc2 = nn.Linear(
            256,
            num_classes
        )

    def forward(self, x):

        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.relu3(x)

        x = self.flatten(x)

        x = self.fc1(x)
        x = self.relu4(x)

        x = self.dropout(x)

        x = self.fc2(x)

        return x
