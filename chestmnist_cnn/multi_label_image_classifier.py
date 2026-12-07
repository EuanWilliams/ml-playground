"""Image classifier implementing ChestMNISTCNN for multi-label classification of chest x-ray images."""

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Any

import numpy as np
from torch import Tensor
from torchvision.io import decode_image, ImageReadMode

from common_chestmnist import DEVICE, find_model_file
from chestmnist_cnn import ChestMNISTCNN, INDEX_TO_CLASS

DEFAULT_MODEL_DIR = "chestmnist_cnn/temp_models/chestmnist_cnn_it_0"

IMAGE_TEST = "chestmnist_cnn/dataset/test_image.png"

SCORE_PRECISION = 4

MIN_CLASS_CONFIDENCE = 0.01

DEFAULT_PREDICTION_THRESHOLD = 0.5


@dataclass
class MultiLabelClassificationResult:
    classes: List[str]
    all_results: Dict[str, float]  # class: score


class ChestMNISTImageClassifier:
    def __init__(self, model_dir: str) -> None:
        model_path = find_model_file(model_dir)
        model_version_json_file = os.path.join(model_dir, "model_version.json")
        self.model = ChestMNISTCNN.from_file(model_path)
        self.model_version = self._read_model_version(model_version_json_file)
        self._thresholds = self._prepare_thresholds()

    def _read_model_version(self, model_version_path: str) -> Dict[str, Any]:
        """Reads the model version from the provided path"""

        with open(model_version_path, "r") as f:
            model_version: Dict[str, Any] = json.load(f)

        return model_version

    def _prepare_thresholds(self) -> Dict[str, float]:
        """Loads thresholds from model version if present, if not return defaults"""

        if (thresholds := self.model_version.get("thresholds")) is not None:
            assert isinstance(thresholds, dict)
            return thresholds
        else:
            print(f"No thresholds found in model version, using default prediction threshold {DEFAULT_PREDICTION_THRESHOLD}")
            return {class_: DEFAULT_PREDICTION_THRESHOLD for class_ in INDEX_TO_CLASS.values()}

    def set_thresholds(self, thresholds: Dict[str, float]) -> None:
        """Sets the thresholds for each class"""

        self._thresholds = thresholds

    def predict(self, x: Tensor) -> List[MultiLabelClassificationResult]:
        """Runs prediction on the provided image(s)"""

        predictions = self.model.predict(x).cpu()

        results = []
        for prediction in predictions:
            result = np.argsort(-prediction).tolist()

            all_results = {
                INDEX_TO_CLASS[str(index)]: round(float(prediction[index]), SCORE_PRECISION)
                for index in result
                if float(prediction[index]) >= MIN_CLASS_CONFIDENCE
            }
            classes = [class_ for class_, score in all_results.items() if score >= self._thresholds[class_]]
            results.append(
                MultiLabelClassificationResult(
                    classes=classes,
                    all_results=all_results,
                )
            )

        return results


def main() -> None:
    """Main function"""

    img = decode_image(IMAGE_TEST, mode=ImageReadMode.GRAY)  # uint8, (3, H, W), values 0–255
    img = img.float() / 255.0  # float32 in [0, 1]
    batch = img.unsqueeze(0)  # (1, 3, H, W) for a model
    batch = batch.to(DEVICE)

    classifier = ChestMNISTImageClassifier(DEFAULT_MODEL_DIR)
    result = classifier.predict(batch)
    print(result)


if __name__ == "__main__":
    main()
