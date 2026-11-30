"""Script for tuning class thresholds on the validation dataset."""
import argparse

from multi_label_image_classifier import ChestMNISTImageClassifier, MultiLabelClassificationResult

THRESHOLDS_TO_TEST = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def main(opt: argparse.Namespace) -> None:
    """Main function"""




if __name__ == "__main__":
    parser = argparse.ArgumentParser("Tune thresholds for all classes of a given model")
    parser.add_argument("--model-dir", type=str, required=True, help="Directory of the model to evaluate")
    args = parser.parse_args()

    main(args)