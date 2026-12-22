import os
import numpy as np
import torch

from torch.utils.data import Dataset, random_split

CLASSES = [
    "apple", "banana", "car", "cat", "dog",
    "house", "tree", "fish", "star", "circle",
    "clock", "bicycle", "flower", "sun", "airplane"
]


class QuickDrawDataset(Dataset):

    def __init__(self, root):

        self.images = []
        self.labels = []

        for label, class_name in enumerate(CLASSES):

            path = os.path.join(
                root,
                class_name + ".npy"
            )

            data = np.load(path, mmap_mode="r")

            for i in range(1500):

                image = np.array(
                    data[i],
                    dtype=np.float32
                ).reshape(28, 28)

                image = image / 255.0

                self.images.append(image)
                self.labels.append(label)

        self.images = np.array(self.images)
        self.labels = np.array(self.labels)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image = torch.tensor(
            self.images[index],
            dtype=torch.float32
        ).unsqueeze(0)

        label = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return image, label


if __name__ == "__main__":

    dataset = QuickDrawDataset("dataset/raw")

    print("Total images:", len(dataset))
    print("Number of classes:", len(CLASSES))

    train_size = 15750
    val_size = 3375
    test_size = 3375

    train_set, val_set, test_set = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    print("Training:", len(train_set))
    print("Validation:", len(val_set))
    print("Testing:", len(test_set))
