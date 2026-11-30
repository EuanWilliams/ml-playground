"""For training the ChestMNISTCNN model using the training dataset"""

import argparse
import os
import json
import statistics
from copy import deepcopy
from datetime import datetime

import torch
from torch import Tensor, nn, optim
from torch.utils.data import DataLoader
from torchinfo import summary
from tqdm import tqdm

from common import DEVICE, prepare_dataset, TEST_SPLIT, TRAIN_SPLIT, RANDOM_SEED, BATCH_SIZE, VAL_SPLIT, IMAGE_SIZE
from chestmnist_cnn import ChestMNISTCNN, N_CHANNELS

MODEL_OUTPUT_DIR = "chestmnist_cnn/temp_models/"
MODEL_SUMMARY_FILENAME = "model_summary.txt"
MODEL_VERSION_FILENAME = "model_version.json"

LEARNING_RATE = 0.001

EPOCHS = 1


# def training_eval_model(classifier: ChestMNISTCNN, val_dataloader: DataLoader[Tensor]) -> float:
#     """Evaluates the model against the validation set, separate to the function in test.py as this is used during training to quickly evaluate the model after
#     each epoch"""
#
#     print("Evaluating model against validation set...")
#     accuracy = Accuracy(task='multiclass', num_classes=NUM_CLASSES).to(DEVICE)
#
#     classifier.eval()
#     with torch.no_grad():
#         for data, targets in tqdm(val_dataloader):
#             data = data.to(DEVICE)
#             targets = targets.to(DEVICE)
#             scores = classifier(data)
#             _, predictions = scores.max(1)
#             accuracy.update(predictions, targets)
#
#     accuracy_result = accuracy.compute()
#     return accuracy_result.item()


def write_model_details(model: ChestMNISTCNN, model_output_dir: str, iteration: int) -> None:
    """Writes a summary of the model to the provided path"""

    model_summary = summary(
        model, input_size=(1, N_CHANNELS, IMAGE_SIZE, IMAGE_SIZE), col_names=["input_size", "output_size", "num_params", "kernel_size", "mult_adds"], verbose=0
    )
    with open(os.path.join(model_output_dir, MODEL_SUMMARY_FILENAME), "w") as f:
        f.write(str(model_summary))

    model_version = {
        "iteration": iteration,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "random_seed": RANDOM_SEED,
        "batch_size": BATCH_SIZE,
        "train_split": TRAIN_SPLIT,
        "val_split": VAL_SPLIT,
        "test_split": TEST_SPLIT,
        "image_size": IMAGE_SIZE,
        "n_channels": N_CHANNELS,
        "date_time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
    }
    with open(os.path.join(model_output_dir, MODEL_VERSION_FILENAME), "w") as f:
        f.write(json.dumps(model_version, indent=4))


def train_model(train_dataloader: DataLoader[Tensor], val_dataloader: DataLoader[Tensor]) -> ChestMNISTCNN:
    """Trains the model"""

    model = ChestMNISTCNN().to(DEVICE)

    # Use a BCEWithLogitsLoss loss function for multi-label classification. BCE stands for Binary Cross Entropy, it combines a Sigmoid layer and the BCELoss in
    # one single class.
    loss_function = nn.BCEWithLogitsLoss()
    optimiser = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_model_state_dict = None
    best_model_accuracy = 0.0
    best_model_epoch = 0

    for epoch in range(EPOCHS):
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        model.train()  # important as in eval_model_train we set the model to eval mode.

        batch_loss = []
        for data, targets in tqdm(train_dataloader):
            data = data.to(device=DEVICE)
            targets = targets.to(device=DEVICE, dtype=torch.float32)
            logits = model(data)
            loss = loss_function(logits, targets)
            batch_loss.append(loss.item())
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

        # accuracy = training_eval_model(model, val_dataloader=val_dataloader)
        # if best_model_state_dict is None or accuracy > best_model_accuracy:
        #     best_model_state_dict = deepcopy(model.state_dict())
        #     best_model_accuracy = accuracy
        #     best_model_epoch = epoch + 1

        # print(f"Finished epoch {epoch + 1}, loss={statistics.mean(batch_loss)}, val accuracy={accuracy}%")

    # assert best_model_state_dict is not None
    # best_model = ChestMNISTCNN()
    # best_model.load_state_dict(best_model_state_dict)
    print("Finished training")
    print(f"Best model was from epoch {best_model_epoch} with accuracy {best_model_accuracy:.2f}")
    return model


def save_model(model: ChestMNISTCNN, output_dir: str, iteration: int) -> None:
    """Saves the model to the provided path"""

    model_output_path = os.path.join(output_dir, f"chestmnist_cnn_it_{iteration}.pth")
    torch.save(model.state_dict(), model_output_path)
    print(f"Saved model to {model_output_path}")


def main(opt: argparse.Namespace) -> None:
    """Main function"""

    model_output_dir = os.path.join(MODEL_OUTPUT_DIR, f"chestmnist_cnn_it_{opt.iteration}")
    if os.path.exists(model_output_dir):
        raise ValueError(f"Output path already exists, please use a different iteration number, aborting training: {model_output_dir}")

    os.makedirs(model_output_dir, exist_ok=True)

    train, val, test = prepare_dataset()

    # train model
    trained_model = train_model(train, val)
    save_model(trained_model, model_output_dir, opt.iteration)
    save_model(trained_model, model_output_dir, opt.iteration)
    write_model_details(trained_model, model_output_dir, opt.iteration)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Train a classification model on the ChestMNIST dataset, of chest scan imagery")
    parser.add_argument("--iteration", type=int, required=True, help="Iteration of the model to train")
    args = parser.parse_args()

    main(args)
