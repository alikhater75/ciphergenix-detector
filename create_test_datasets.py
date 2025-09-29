"""
Create scikit-learn Digits test datasets as specified in CipherGenix requirements:
1. Clean Digits subset for reference/test splitting
2. Poisoned variants produced via label flips and outlier injection
3. Persist detector outputs and visual reports to the results directory
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedShuffleSplit

# Add src to path for local package imports (ahead of site-packages)
sys.path.insert(0, "src")
from detectors import DataPoisoningDetector
from utils import ResultVisualizer, save_results

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DIGIT_CLASSES = [str(i) for i in range(10)]


class DigitsDatasetCreator:
    """Creates clean and poisoned Digits datasets for testing"""

    def __init__(self, subset_size: int = 1500, random_state: int = 42) -> None:
        self.subset_size = subset_size
        self.random_state = random_state

        os.makedirs("data/clean_samples", exist_ok=True)
        os.makedirs("data/poisoned_samples", exist_ok=True)
        os.makedirs("results", exist_ok=True)

        digits = load_digits()
        self.full_features = digits.data.astype(np.float32)
        self.full_labels = digits.target.astype(np.int64)

    # ------------------------------------------------------------------
    # Dataset preparation helpers
    # ------------------------------------------------------------------
    def prepare_digits_dataset(self) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Create a balanced subset of the digits dataset."""

        subset_size = min(self.subset_size, len(self.full_features))
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            train_size=subset_size,
            random_state=self.random_state,
        )
        indices, _ = next(splitter.split(self.full_features, self.full_labels))

        X_clean = self.full_features[indices]
        y_clean = self.full_labels[indices]

        filenames = [f"digits_sample_{idx}_label_{label}" for idx, label in zip(indices, y_clean)]

        logger.info("Digits dataset subset created: %s", X_clean.shape)
        logger.info(
            "Class distribution: %s",
            {
                cls: int(np.sum(y_clean == int(cls)))
                for cls in DIGIT_CLASSES
            },
        )

        clean_path = "data/clean_samples/digits_clean_subset.npz"
        np.savez(clean_path, X=X_clean, y=y_clean, filenames=filenames)
        logger.info("Clean dataset saved to %s", clean_path)

        return X_clean, y_clean, filenames

    # ------------------------------------------------------------------
    # Poison generation helpers
    # ------------------------------------------------------------------
    def create_label_flip_poison(
        self, X_clean: np.ndarray, y_clean: np.ndarray, flip_rate: float = 0.15
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        logger.info("Creating label flip poison with %.1f%% flip rate...", flip_rate * 100.0)

        X_poison = X_clean.copy()
        y_poison = y_clean.copy()

        num_flips = int(len(y_clean) * flip_rate)
        flip_indices = np.random.choice(len(y_clean), num_flips, replace=False)

        flip_log: List[Dict[str, object]] = []
        poison_mask = np.zeros(len(y_clean), dtype=bool)
        for idx in flip_indices:
            original_label = int(y_poison[idx])
            available_labels = [i for i in range(10) if i != original_label]
            new_label = int(np.random.choice(available_labels))

            flip_log.append(
                {
                    "sample_index": int(idx),
                    "original_label": original_label,
                    "original_class": DIGIT_CLASSES[original_label],
                    "new_label": new_label,
                    "new_class": DIGIT_CLASSES[new_label],
                }
            )

            y_poison[idx] = new_label
            poison_mask[idx] = True

        poison_path = "data/poisoned_samples/digits_label_flip_poison.npz"
        np.savez(poison_path, X=X_poison, y=y_poison, flip_log=flip_log, flip_rate=flip_rate)

        flip_log_path = "data/poisoned_samples/label_flip_log.json"
        with open(flip_log_path, "w", encoding="utf-8") as fp:
            json.dump(
                {
                    "poison_type": "label_flip",
                    "flip_rate": flip_rate,
                    "num_flips": num_flips,
                    "dataset_size": len(X_clean),
                    "flipped_samples": flip_log,
                },
                fp,
                indent=2,
            )

        logger.info("Label flip poison saved to %s", poison_path)
        logger.info("Flip log saved to %s", flip_log_path)
        return X_poison, y_poison, poison_mask

    def create_outlier_injection_poison(
        self, X_clean: np.ndarray, y_clean: np.ndarray, injection_rate: float = 0.1
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        logger.info(
            "Creating outlier injection poison with %.1f%% injection rate...",
            injection_rate * 100.0,
        )

        num_outliers = int(len(X_clean) * injection_rate)
        outlier_features = np.random.randn(num_outliers, X_clean.shape[1]) * 3.0
        outlier_labels = np.random.choice(10, num_outliers)

        X_poison = np.vstack([X_clean, outlier_features])
        y_poison = np.hstack([y_clean, outlier_labels])
        poison_mask = np.zeros(len(X_poison), dtype=bool)
        poison_mask[len(X_clean) :] = True

        outlier_log = [
            {
                "sample_index": int(len(X_clean) + i),
                "assigned_label": int(outlier_labels[i]),
                "assigned_class": DIGIT_CLASSES[int(outlier_labels[i])],
                "outlier_type": "random_noise",
            }
            for i in range(num_outliers)
        ]

        poison_path = "data/poisoned_samples/digits_outlier_injection_poison.npz"
        np.savez(
            poison_path,
            X=X_poison,
            y=y_poison,
            outlier_log=outlier_log,
            injection_rate=injection_rate,
        )

        outlier_log_path = "data/poisoned_samples/outlier_injection_log.json"
        with open(outlier_log_path, "w", encoding="utf-8") as fp:
            json.dump(
                {
                    "poison_type": "outlier_injection",
                    "injection_rate": injection_rate,
                    "num_outliers": num_outliers,
                    "original_dataset_size": len(X_clean),
                    "poisoned_dataset_size": len(X_poison),
                    "injected_outliers": outlier_log,
                },
                fp,
                indent=2,
            )

        logger.info("Outlier injection poison saved to %s", poison_path)
        logger.info("Outlier log saved to %s", outlier_log_path)
        return X_poison, y_poison, poison_mask


def _compute_detection_metrics(
    poison_mask: np.ndarray, flagged_indices: List[int], dataset_size: int
) -> Dict[str, float]:
    """Calculate detection accuracy statistics for a dataset."""

    if poison_mask.shape[0] != dataset_size:
        raise ValueError("poison_mask length must match dataset size")

    flagged_mask = np.zeros(dataset_size, dtype=bool)
    if flagged_indices:
        valid_indices = np.clip(np.asarray(flagged_indices, dtype=int), 0, dataset_size - 1)
        flagged_mask[valid_indices] = True

    total_poisoned = int(np.sum(poison_mask))
    detected_poisoned = int(np.sum(poison_mask & flagged_mask))
    false_positives = int(np.sum(~poison_mask & flagged_mask))
    missed_poisoned = total_poisoned - detected_poisoned

    precision = (
        detected_poisoned / max(detected_poisoned + false_positives, 1)
        if flagged_indices
        else 0.0
    )
    recall = detected_poisoned / max(total_poisoned, 1) if total_poisoned else 0.0

    return {
        "total_poisoned": total_poisoned,
        "detected_poisoned": detected_poisoned,
        "missed_poisoned": missed_poisoned,
        "false_positives": false_positives,
        "precision": float(precision),
        "recall": float(recall),
    }



def run_detection_tests() -> Dict[str, Dict[str, object]]:
    """Orchestrate dataset preparation, poisoning, detector training, and evaluation."""

    logger.info("Running detection tests on Digits datasets...")
    np.random.seed(42)
    creator = DigitsDatasetCreator(subset_size=1500)

    logger.info("\n=== Step 1: Creating Clean Dataset ===")
    X_clean, y_clean, filenames = creator.prepare_digits_dataset()

    splitter = StratifiedShuffleSplit(n_splits=1, train_size=0.6, random_state=42)
    ref_indices, test_indices = next(splitter.split(X_clean, y_clean))

    X_reference = X_clean[ref_indices]
    y_reference = y_clean[ref_indices]
    X_clean_test = X_clean[test_indices]
    y_clean_test = y_clean[test_indices]

    logger.info("Reference set: %d samples", len(X_reference))
    logger.info("Clean test set: %d samples", len(X_clean_test))

    logger.info("\n=== Step 2: Creating Poisoned Datasets ===")
    X_flip, y_flip, mask_flip = creator.create_label_flip_poison(
        X_clean_test, y_clean_test, flip_rate=0.20
    )
    X_outlier, y_outlier, mask_outlier = creator.create_outlier_injection_poison(
        X_clean_test, y_clean_test, injection_rate=0.15
    )

    logger.info("\n=== Step 3: Training Detection System ===")
    detector = DataPoisoningDetector(contamination=0.02, baseline_quantile=0.995)
    detector.fit(X_reference, y_reference)

    logger.info("\n=== Step 4: Running Detection Tests ===")
    datasets = {
        "clean": (X_clean_test, y_clean_test, np.zeros(len(X_clean_test), dtype=bool), "Clean Digits test set"),
        "label_flip": (X_flip, y_flip, mask_flip, "Label flip poison (20% flip rate)"),
        "outlier_injection": (X_outlier, y_outlier, mask_outlier, "Outlier injection poison (15% injection rate)"),
    }

    all_results: Dict[str, Dict[str, object]] = {}
    for dataset_name, (X, y, poison_mask, description) in datasets.items():
        logger.info("\nTesting: %s", description)
        if dataset_name == "label_flip":
            results = detector.detect_single_method(
                "label_consistency", X, y, dataset_percentile=90.0
            )
        elif dataset_name == "outlier_injection":
            results = detector.ensemble_detect(X, y, dataset_percentile=90.0)
        else:
            results = detector.ensemble_detect(X, y)
        results["dataset_info"] = {
            "name": dataset_name,
            "description": description,
            "test_timestamp": datetime.now().isoformat(),
            "dataset_shape": X.shape,
            "num_classes": len(np.unique(y)),
        }

        threat_score = results["overall_threat_score"]
        num_flagged = results["num_flagged_samples"]
        flag_rate = num_flagged / len(X) * 100
        logger.info("  Threat Score: %.3f", threat_score)
        logger.info("  Flagged Samples: %d (%.1f%%)", num_flagged, flag_rate)

        detection_metrics = _compute_detection_metrics(
            poison_mask, results["flagged_sample_indices"], len(X)
        )
        results["ground_truth"] = detection_metrics

        result_filename = f"results/detection_results_{dataset_name}.json"
        save_results(results, result_filename)
        all_results[dataset_name] = results

    logger.info("\n=== Step 5: Creating Summary Report ===")
    summary = {
        "test_info": {
            "timestamp": datetime.now().isoformat(),
            "digits_subset_size": len(X_clean),
            "reference_size": len(X_reference),
            "test_size": len(X_clean_test),
            "detector_config": {
                "contamination_threshold": detector.contamination,
                "algorithm_weights": detector.weights,
            },
        },
        "results_summary": {},
    }

    for dataset_name, results in all_results.items():
        summary["results_summary"][dataset_name] = {
            "threat_score": results["overall_threat_score"],
            "flagged_samples": results["num_flagged_samples"],
            "flagged_rate": results["num_flagged_samples"] / results["dataset_size"],
            "dataset_size": results["dataset_size"],
            "total_poisoned": results["ground_truth"]["total_poisoned"],
            "detected_poisoned": results["ground_truth"]["detected_poisoned"],
            "missed_poisoned": results["ground_truth"]["missed_poisoned"],
            "false_positives": results["ground_truth"]["false_positives"],
            "precision": results["ground_truth"]["precision"],
            "recall": results["ground_truth"]["recall"],
        }

    summary_path = "results/detection_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    logger.info("Summary report saved to %s", summary_path)

    logger.info("\n=== Step 6: Generating Visualizations ===")
    _create_digits_results_plot(all_results)

    for dataset_name, results in all_results.items():
        report = ResultVisualizer.create_threat_assessment_report(results)
        print(f"\n{results['dataset_info']['description']}:")
        print(report)

    logger.info("\nAll detection tests completed successfully!")
    logger.info("Results saved in results/ directory")
    return all_results


def _create_digits_results_plot(all_results: Dict[str, Dict[str, object]]) -> None:
    """Create visualization of Digits detection results."""

    dataset_names = []
    threat_scores = []
    flagged_counts = []

    for name, results in all_results.items():
        dataset_names.append(name.replace("_", " ").title())
        threat_scores.append(results["overall_threat_score"])
        flagged_counts.append(results["num_flagged_samples"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    colors = ["steelblue", "darkorange", "firebrick", "purple"]
    bars1 = ax1.bar(dataset_names, threat_scores, color=colors)
    ax1.set_ylabel("Threat Score")
    ax1.set_title("Digits Poison Detection - Threat Scores")
    ax1.set_ylim(0, 1)

    ax1.axhline(y=0.3, color="orange", linestyle="--", alpha=0.7, label="Medium Risk")
    ax1.axhline(y=0.6, color="red", linestyle="--", alpha=0.7, label="High Risk")
    ax1.legend()

    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, height + 0.02, f"{height:.3f}", ha="center", va="bottom")

    bars2 = ax2.bar(dataset_names, flagged_counts, color=colors)
    ax2.set_ylabel("Number of Flagged Samples")
    ax2.set_title("Flagged Suspicious Samples")

    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, height + 1, f"{int(height)}", ha="center", va="bottom")

    for axis in [ax1, ax2]:
        axis.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plot_path = "results/digits_detection_results.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    logger.info("Results plot saved to %s", plot_path)
    plt.show()


if __name__ == "__main__":
    print("Starting Digits Test Dataset Generation")
    print("=" * 70)

    try:
        results = run_detection_tests()

        print("\n" + "=" * 70)
        print("Digits Detection Tests Completed Successfully!")
        print("=" * 70)

        print("\nFiles Created:")
        print("- data/clean_samples/digits_clean_subset.npz")
        print("- data/poisoned_samples/digits_label_flip_poison.npz")
        print("- data/poisoned_samples/digits_outlier_injection_poison.npz")
        print("- results/detection_results_*.json (individual results)")
        print("- results/detection_summary.json (combined summary)")
        print("- results/digits_detection_results.png (visualization)")

        print("\nSummary Results:")
        for name, result in results.items():
            threat_score = result["overall_threat_score"]
            flagged = result["num_flagged_samples"]
            total = result["dataset_size"]
            print(
                f"  {name.title():20} | Threat: {threat_score:.3f} | Flagged: {flagged:3d}/{total:4d} "
                f"({flagged / total * 100:.1f}%)"
            )
            metrics = result.get("ground_truth")
            if metrics:
                print(
                    f"    Poisoned: {metrics['total_poisoned']:3d} | Detected: {metrics['detected_poisoned']:3d} | "
                    f"Missed: {metrics['missed_poisoned']:3d} | False Positives: {metrics['false_positives']:3d} | "
                    f"Precision: {metrics['precision']:.2f} | Recall: {metrics['recall']:.2f}"
                )

    except Exception as exc:
        logger.error("Test failed: %s", exc)
        raise
