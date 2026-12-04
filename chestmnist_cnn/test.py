import argparse
import os
from typing import Dict, Counter as CounterT, Counter, Tuple

from huggingface_hub.utils import tqdm
from torch import Tensor
from torch.utils.data import DataLoader

from common import prepare_dataset, DEVICE, find_model_file
from chestmnist_cnn import INDEX_TO_CLASS
from multi_label_image_classifier import ChestMNISTImageClassifier

EVALUATION_DIR = "evaluation/"

ResultsByClass = Dict[str, CounterT[str]]
MetricByClass = Dict[str, float]

TRUE_POSITIVE = "tp"
FALSE_POSITIVE = "fp"
TRUE_NEGATIVE = "tn"
FALSE_NEGATIVE = "fn"


def calculate_class_precision_recall_f1(class_results: ResultsByClass) -> Tuple[MetricByClass, MetricByClass, MetricByClass]:
    """Calculates the precision, recall, and f1 score of each class"""

    class_precision: MetricByClass = {}
    class_recall: MetricByClass = {}
    class_f1: MetricByClass = {}
    for class_, result_counter in class_results.items():
        true_positives = result_counter[TRUE_POSITIVE]
        false_positives = result_counter[FALSE_POSITIVE]
        false_negatives = result_counter[FALSE_NEGATIVE]

        precision = true_positives / (true_positives + false_positives) if true_positives + false_positives != 0 else 0
        recall = true_positives / (true_positives + false_negatives) if true_positives + false_negatives != 0 else 0
        f1 = (2 * (precision * recall)) / (precision + recall) if precision + recall != 0 else 0

        class_precision[class_] = precision
        class_recall[class_] = recall
        class_f1[class_] = f1

    return class_precision, class_recall, class_f1


def eval_model(classifier: ChestMNISTImageClassifier, dataset: DataLoader[Tensor]) -> Dict[str, CounterT[str]]:
    """Evaluates the model against the provided dataset set"""

    # Counter of class: {tp, fp, fn}
    class_results: ResultsByClass = {class_name: Counter() for class_name in INDEX_TO_CLASS.values()}

    for data, labels in tqdm(dataset):
        data = data.to(DEVICE)
        results = classifier.predict(data)

        for labels_index, result in enumerate(results):
            predicted_classes = set(result.classes)
            ground_truth_classes = set()
            for index, label in enumerate(labels[labels_index]):
                # labels are in "multi-hot format": [0, 1, 0, 1...] where 1 means the index of the class is present
                # EG: with classes of {"0": "test", "1": "test_2", "2": "test_3"}, [0, 1, 0] would mean only test_2 is present.
                if label.item() == 1:
                    ground_truth_classes.add(INDEX_TO_CLASS[str(index)])

            for class_ in INDEX_TO_CLASS.values():
                if class_ in ground_truth_classes:
                    # We expect this class to be detected in this image.
                    if class_ in predicted_classes:
                        class_results[class_][TRUE_POSITIVE] += 1
                    else:
                        class_results[class_][FALSE_NEGATIVE] += 1
                else:
                    # We do not expect this class to be detected in this image
                    if class_ not in predicted_classes:
                        class_results[class_][TRUE_NEGATIVE] += 1
                    else:
                        class_results[class_][FALSE_POSITIVE] += 1

    for class_name, results_counter in class_results.items():
        assert results_counter.total() == len(dataset.dataset), f"Incorrect number of results for class {class_name}, expected {len(dataset.dataset)}, got {results_counter.total()}"

    return class_results

def main(opt: argparse.Namespace) -> None:
    """Main function"""

    evaluation_dir = os.path.join(opt.model_dir, EVALUATION_DIR)
    os.makedirs(evaluation_dir, exist_ok=True)

    _, _, test = prepare_dataset()
    model_path = find_model_file(opt.model_dir)
    model_version_json_file = os.path.join(opt.model_dir, "model_version.json")
    image_classifier = ChestMNISTImageClassifier(model_path, model_version_json_file)

    class_results = eval_model(image_classifier, test)
    class_precision_results, class_recall_results, class_f1_results = calculate_class_precision_recall_f1(class_results)
    for class_ in class_precision_results.keys():
        print(f"Class {class_} results; Precision: {class_precision_results[class_]}; Recall: {class_recall_results[class_]}; F1: {class_f1_results[class_]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Evaluate a model")
    parser.add_argument("--model-dir", type=str, required=True, help="Directory of the model to evaluate")
    args = parser.parse_args()

    main(args)
