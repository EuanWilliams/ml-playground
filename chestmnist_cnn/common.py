import os
from typing import Tuple

import cv2
import numpy as np
import torchvision
from matplotlib import pyplot as plt

from medmnist import ChestMNIST, INFO
from torchvision import transforms
from torch import Generator
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision.transforms import transforms

DATASET_DOWNLOAD_DIR = "chestmnist_cnn/dataset/"

TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
assert sum([TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT]) == 1.0

RANDOM_SEED = 530
RANDOM = Generator().manual_seed(RANDOM_SEED)

BATCH_SIZE = 256
IMAGE_SIZE = 64
NUM_WORKERS = 4

DEVICE = "mps"

MODEL_FILE_EXTENSION = ".pth"


# Used to extract test image from dataset.
# image, labels = train[0]
# img = image.squeeze(0).numpy()  # [64, 64], range -1 to 1
# img = ((img * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)  # undo Normalize, scale to 0-255
# cv2.imwrite("dataset/test_image.png", img)


def prepare_dataset() -> Tuple[DataLoader[Tensor], DataLoader[Tensor], DataLoader[Tensor]]:
    """Prepares the dataset, downloads if needed, splits into train, validation, and test splits"""

    print("Preparing ChestMNIST dataset")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=[0.5], std=[0.5])])

    train = ChestMNIST(split="train", size=IMAGE_SIZE, transform=transform, download=True, root=DATASET_DOWNLOAD_DIR)
    val = ChestMNIST(split="val", size=IMAGE_SIZE, transform=transform, download=True, root=DATASET_DOWNLOAD_DIR)
    test = ChestMNIST(split="test", size=IMAGE_SIZE, transform=transform, download=True, root=DATASET_DOWNLOAD_DIR)

    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, persistent_workers=NUM_WORKERS > 0)
    val_loader = DataLoader(val, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, persistent_workers=NUM_WORKERS > 0)
    test_loader = DataLoader(test, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    print("Done preparing dataset")
    return train_loader, val_loader, test_loader


def show_sample(dataloader: DataLoader[Tensor]) -> None:
    """Displays sample of dataset"""

    # get some random training images
    dataiter = iter(dataloader)
    images, labels = next(dataiter)
    image = torchvision.utils.make_grid(images)

    npimg = image.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.show()


if __name__ == "__main__":
    train, val, test = prepare_dataset()
    show_sample(train)
    index_to_class = INFO["chestmnist"]["label"]
    print(index_to_class)


def find_model_file(model_dir: str) -> str:
    """Finds the model file in the provided directory"""

    for file in os.listdir(model_dir):
        if file.endswith(MODEL_FILE_EXTENSION):
            return os.path.join(model_dir, file)

    raise FileNotFoundError(f"No model file found in {model_dir} with extension {MODEL_FILE_EXTENSION}")
