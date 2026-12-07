import argparse
import json
import os
from typing import Dict, Counter as CounterT, Counter, Tuple

from tqdm import tqdm
from matplotlib import pyplot as plt
from torch import Tensor
from torch.utils.data import DataLoader

from common_chestmnist import prepare_dataset, DEVICE
from chestmnist_cnn import INDEX_TO_CLASS
from multi_label_image_classifier import ChestMNISTImageClassifier

EVALUATION_DIR = "evaluation/"

ResultsByClass = Dict[str, CounterT[str]]
MetricByClass = Dict[str, float]

TRUE_POSITIVE = "tp"
FALSE_POSITIVE = "fp"
TRUE_NEGATIVE = "tn"
FALSE_NEGATIVE = "fn"


def write_results(
    class_precision: MetricByClass,
    class_recall: MetricByClass,
    class_f1: MetricByClass,
    overall_precision: float,
    overall_recall: float,
    overall_f1: float,
    evaluation_dir: str,
) -> None:
    """Writes the class metrics to a file"""

    metrics_output_path = os.path.join(evaluation_dir, "results.json")
    output_json = {
        "all_classes": {
            "precision": round(overall_precision, 4),
            "recall": round(overall_recall, 4),
            "f1": round(overall_f1, 4),
        },
        "class_metrics": {
            class_: {
                "precision": round(class_precision[class_], 4),
                "recall": round(class_recall[class_], 4),
                "f1": round(class_f1[class_], 4),
            }
            for class_ in class_precision.keys()
        },
    }
    with open(metrics_output_path, "w") as f:
        f.write(json.dumps(output_json, indent=4))


def calculate_overall_results(class_precision: MetricByClass, class_recall: MetricByClass, class_f1: MetricByClass) -> Tuple[float, float, float]:
    """Calculates the overall precision, recall, and f1 score across all classes"""

    overall_precision = sum(class_precision.values()) / len(class_precision) if class_precision else 0
    overall_recall = sum(class_recall.values()) / len(class_recall) if class_recall else 0
    overall_f1 = sum(class_f1.values()) / len(class_f1) if class_f1 else 0

    return overall_precision, overall_recall, overall_f1


def write_performance_graphs(precision_by_class: MetricByClass, recall_by_class: MetricByClass, f1_by_class: MetricByClass, evaluation_dir: str) -> None:
    """Writes precision, recall and f1 graphs to files"""

    classes = list(precision_by_class.keys())
    precisions = [precision_by_class[class_] for class_ in classes]
    recalls = [recall_by_class[class_] for class_ in classes]
    accuracies = [0 for _ in classes]  # Accuracy not provided, set to 0
    f1 = [f1_by_class[class_] for class_ in classes]

    colours = ["blue", "orange", "green", "red", "purple", "brown", "pink", "gray", "olive", "cyan"]
    for metric_name, metric_values in [("precision", precisions), ("recall", recalls), ("accuracy", accuracies), ("f1", f1)]:
        plt.figure(figsize=(10, 6))
        plt.bar(classes, metric_values, color=colours)  # type: ignore[arg-type]
        plt.xlabel("Class")
        plt.ylabel(metric_name.capitalize())
        plt.title(f"{metric_name.capitalize()} per Class")
        plt.xticks(rotation=45)
        plt.ylim(0, 1)
        plt.grid(axis="y")
        plt.tight_layout()

        graph_path = os.path.join(evaluation_dir, f"{metric_name}_per_class.png")
        plt.savefig(graph_path)
        plt.close()

    print(f"Performance graphs saved to {evaluation_dir}")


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

    print("Evaluating model")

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
        assert results_counter.total() == len(
            dataset.dataset
        ), f"Incorrect number of results for class {class_name}, expected {len(dataset.dataset)}, got {results_counter.total()}"  # type: ignore[arg-type]

    return class_results


def main(opt: argparse.Namespace) -> None:
    """Main function"""

    evaluation_dir = os.path.join(opt.model_dir, EVALUATION_DIR)
    os.makedirs(evaluation_dir, exist_ok=True)

    _, _, test = prepare_dataset()
    image_classifier = ChestMNISTImageClassifier(opt.model_dir)

    class_results = eval_model(image_classifier, test)
    class_precision_results, class_recall_results, class_f1_results = calculate_class_precision_recall_f1(class_results)
    for class_ in class_precision_results.keys():
        print(
            f"Class {class_}; Precision: {round(class_precision_results[class_] * 100, 4)}%; Recall: {round(class_recall_results[class_] * 100, 4)}%; F1: {round(class_f1_results[class_] * 100, 4)}%"
        )

    overall_precision, overall_recall, overall_f1 = calculate_overall_results(class_precision_results, class_recall_results, class_f1_results)
    print(
        f"Overall Precision: {round(overall_precision * 100, 4)}%; Overall Recall: {round(overall_recall * 100, 4)}%; Overall F1: {round(overall_f1 * 100, 4)}%"
    )
    write_performance_graphs(class_precision_results, class_recall_results, class_f1_results, evaluation_dir)
    write_results(class_precision_results, class_recall_results, class_f1_results, overall_precision, overall_recall, overall_f1, evaluation_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Evaluate a model")
    parser.add_argument("--model-dir", type=str, required=True, help="Directory of the model to evaluate")
    args = parser.parse_args()

    main(args)
