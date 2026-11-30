"""Image classifier implementing EurosatCNN"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from torch import Tensor
from torchvision.io import decode_image, ImageReadMode

from common import DEVICE
from chestmnist_cnn import ChestMNISTCNN, INDEX_TO_CLASS


DEFAULT_MODEL_PATH = "chestmnist_cnn/temp_models/medmnist_cnn_it_0/medmnist_cnn_it_0.pth"

IMAGE_TEST = "chestmnist_cnn/dataset/test_image.png"

SCORE_PRECISION = 4

MIN_CLASS_CONFIDENCE = 0.01

PREDICTION_THRESHOLD = 0.5


@dataclass
class MultiLabelClassificationResult:
    classes: List[str]
    all_results: Dict[str, float]  # class: score


class ChestMNISTImageClassifier:
    def __init__(self, model_path: str) -> None:
        self.model = ChestMNISTCNN.from_file(model_path)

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
            classes = [class_ for class_, score in all_results.items() if score >= PREDICTION_THRESHOLD]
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

    classifier = ChestMNISTImageClassifier(DEFAULT_MODEL_PATH)
    result = classifier.predict(batch)
    print(result)


if __name__ == "__main__":
    main()
