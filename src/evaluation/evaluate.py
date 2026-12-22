import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, random_split

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from src.data.prepare_dataset import (
    QuickDrawDataset,
    CLASSES
)

from src.model.cnn import SketchCNN


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


dataset = QuickDrawDataset("dataset/raw")

_, _, test_set = random_split(
    dataset,
    [15750, 3375, 3375],
    generator=torch.Generator().manual_seed(42)
)

test_loader = DataLoader(
    test_set,
    batch_size=64,
    shuffle=False
)


model = SketchCNN().to(DEVICE)

model.load_state_dict(
    torch.load(
        "models/best_model.pth",
        map_location=DEVICE
    )
)

model.eval()

all_predictions = []
all_labels = []


with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=CLASSES
    )
)


cm = confusion_matrix(
    all_labels,
    all_predictions
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASSES
)

display.plot(
    xticks_rotation=45,
    figsize=(12, 12)
)

plt.tight_layout()

plt.savefig("results/confusion_matrix.png")

print("Evaluation completed!")
