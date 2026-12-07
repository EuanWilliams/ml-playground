"""For training the ChestMNISTCNN model using the training dataset"""

import argparse
import os
import json
from copy import deepcopy
from datetime import datetime
from typing import Tuple

import torch
from torch import Tensor, nn, optim
from torch.utils.data import DataLoader
from torchinfo import summary
from torchmetrics.classification import MultilabelAUROC
from tqdm import tqdm

from common_chestmnist import DEVICE, prepare_dataset, RANDOM_SEED, BATCH_SIZE, IMAGE_SIZE
from chestmnist_cnn import ChestMNISTCNN, N_CHANNELS, NUM_CLASSES, INDEX_TO_CLASS, DROPOUT_RATE

MODEL_OUTPUT_DIR = "chestmnist_cnn/temp_models/"
MODEL_SUMMARY_FILENAME = "model_summary.txt"
MODEL_VERSION_FILENAME = "model_version.json"

LEARNING_RATE = 0.004
WEIGHT_DECAY = 0.01

EPOCHS = 16


def training_eval_model(classifier: ChestMNISTCNN, val_dataloader: DataLoader[Tensor], loss_function: nn.Module) -> Tuple[float, float]:
    """Evaluates the model against the validation set, separate to the function in test.py as this is used during training to quickly evaluate the model after
    each epoch"""

    print("Evaluating model against validation set...")
    macro_auroc = MultilabelAUROC(num_labels=NUM_CLASSES, average="macro").to(DEVICE)

    classifier.eval()
    with torch.no_grad():
        running_loss = torch.zeros((), device=DEVICE)
        sample_count = 0
        for data, targets in tqdm(val_dataloader):
            data = data.to(device=DEVICE)
            targets = targets.to(device=DEVICE, dtype=torch.float32)
            logits = classifier(data)
            macro_auroc.update(torch.sigmoid(logits), targets.int())

            loss = loss_function(logits, targets)
            batch_size = targets.size(0)
            running_loss += loss.detach() * batch_size
            sample_count += batch_size

    macro_auroc_value = macro_auroc.compute()
    val_loss = (running_loss / sample_count).item()
    return macro_auroc_value.item(), val_loss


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
        "weight_decay": WEIGHT_DECAY,
        "image_size": IMAGE_SIZE,
        "n_channels": N_CHANNELS,
        "dropout": DROPOUT_RATE,
        "date_time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        "classes": INDEX_TO_CLASS,
    }
    with open(os.path.join(model_output_dir, MODEL_VERSION_FILENAME), "w") as f:
        f.write(json.dumps(model_version, indent=4))


def train_model(train_dataloader: DataLoader[Tensor], val_dataloader: DataLoader[Tensor]) -> ChestMNISTCNN:
    """Trains the model"""

    model = ChestMNISTCNN().to(DEVICE)

    # Use a BCEWithLogitsLoss loss function for multi-label classification. BCE stands for Binary Cross Entropy, it combines a Sigmoid layer and the BCELoss in
    # one single class.
    loss_function = nn.BCEWithLogitsLoss().to(DEVICE)
    optimiser = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_model_state_dict = None
    best_model_auroc_score = 0.0
    best_model_val_loss = 0.0
    best_model_epoch = 0

    for epoch in range(EPOCHS):
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        model.train()  # important as in eval_model_train we set the model to eval mode.

        running_loss = torch.zeros((), device=DEVICE)
        sample_count = 0
        for data, targets in tqdm(train_dataloader):
            data = data.to(device=DEVICE)
            targets = targets.to(device=DEVICE, dtype=torch.float32)
            logits = model(data)
            loss = loss_function(logits, targets)

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

            batch_size = targets.size(0)
            running_loss += loss.detach() * batch_size
            sample_count += batch_size

        macro_auroc_value, val_loss = training_eval_model(model, val_dataloader, loss_function)

        # combine loss and auroc to create a score
        if best_model_state_dict is None or best_model_auroc_score <= macro_auroc_value:
            best_model_state_dict = deepcopy(model.state_dict())
            best_model_auroc_score = macro_auroc_value
            best_model_val_loss = val_loss
            best_model_epoch = epoch + 1

        training_epoch_loss = (running_loss / sample_count).item()  # single sync per epoch
        print(f"Finished epoch {epoch + 1}, train loss={training_epoch_loss}, val_loss={val_loss}, Macro AUROC={macro_auroc_value:.4}")

    assert best_model_state_dict is not None
    best_model = ChestMNISTCNN()
    best_model.load_state_dict(best_model_state_dict)
    print("Finished training")
    print(f"Best model was from epoch {best_model_epoch} with val_loss={best_model_val_loss}, AUROC {best_model_auroc_score:.4f}")
    return best_model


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
    write_model_details(trained_model, model_output_dir, opt.iteration)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Train a classification model on the ChestMNIST dataset, of chest scan imagery")
    parser.add_argument("--iteration", type=int, required=True, help="Iteration of the model to train")
    args = parser.parse_args()

    main(args)
