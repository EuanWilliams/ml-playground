"""Script for tuning class thresholds on the validation dataset."""

import argparse
import json
import os
from typing import Dict

from chestmnist_cnn import INDEX_TO_CLASS
from common import prepare_dataset, find_model_file
from test import eval_model, calculate_class_precision_recall_f1
from multi_label_image_classifier import ChestMNISTImageClassifier

THRESHOLDS_TO_TEST = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def store_thresholds_to_file(thresholds: Dict[str, float], model_version_file: str) -> None:
    """Stores the thresholds to the model version file"""

    if not os.path.exists(model_version_file):
        raise FileNotFoundError(f"Model version file {model_version_file} does not exist")

    with open(model_version_file, "r") as f:
        model_version = json.load(f)

    model_version["thresholds"] = thresholds
    with open(model_version_file, "w") as f:
        json.dump(model_version, f, indent=4)


def main(opt: argparse.Namespace) -> None:
    """Main function"""

    _, val, test = prepare_dataset()
    model_path = find_model_file(opt.model_dir)
    model_version_json_file = os.path.join(opt.model_dir, "model_version.json")
    image_classifier = ChestMNISTImageClassifier(model_path, model_version_json_file)

    # FIXME: very inefficient, should store the raw scores from all predictions on a single pass then sweep the thresholds, allowing a sinle pass rather than N
    class_best_threshold_results: Dict[str, float] = {}  # the best threshold for each class
    class_best_f1_results: Dict[str, float] = {}  # the f1 result for each class at its best threshold
    for threshold in THRESHOLDS_TO_TEST:
        # set the thresholds
        print("Testing threshold: ", threshold)
        image_classifier.set_thresholds({class_: threshold for class_ in INDEX_TO_CLASS.values()})
        class_results = eval_model(image_classifier, val)
        _, _, class_f1_results = calculate_class_precision_recall_f1(class_results)

        for class_, class_threshold_f1_result in class_f1_results.items():
            class_best_f1 = class_best_f1_results.get(class_, 0)
            if class_threshold_f1_result >= class_best_f1:
                class_best_threshold_results[class_] = threshold
                class_best_f1_results[class_] = class_threshold_f1_result

    image_classifier.set_thresholds(class_best_threshold_results)

    print("Running selected thresholds on test set")
    test_class_results = eval_model(image_classifier, test)
    test_class_precision_results, test_class_recall_results, test_class_f1_results = calculate_class_precision_recall_f1(test_class_results)
    for class_ in test_class_precision_results.keys():
        class_selected_threshold = class_best_threshold_results[class_]
        print(f"Class {class_} results:")
        print(f"  Selected threshold: {class_selected_threshold}")
        print(f"  Precision: {test_class_precision_results[class_]}")
        print(f"  Recall: {test_class_recall_results[class_]}")
        print(f"  F1: {test_class_f1_results[class_]}")

    store_thresholds_to_file(class_best_threshold_results, os.path.join(args.model_dir, "model_version.json"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Tune class thresholds")
    parser.add_argument("--model-dir", type=str, required=True, help="Directory of the model to evaluate")
    args = parser.parse_args()

    main(args)
