"""
Utility functions for data loading, preprocessing, and visualization
"""

import numpy as np
import os
import json
from PIL import Image
from typing import Tuple, List, Dict, Optional
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class ImageDatasetLoader:
    """Handles loading and preprocessing of image datasets"""

    def __init__(self, image_size: Tuple[int, int] = (32, 32)):
        self.image_size = image_size
        self.transform = self._preprocess_image

    def _preprocess_image(self, image: Image.Image) -> np.ndarray:
        image = image.convert('RGB')
        image = image.resize(self.image_size, Image.BILINEAR)
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_array = (image_array - 0.5) / 0.5
        return image_array.flatten()

    def load_images_from_directory(self, directory: str) -> Tuple[np.ndarray, List[str]]:
        """
        Load all images from a directory

        Returns:
            images: numpy array of shape (n_samples, height*width*channels)
            filenames: list of filenames
        """
        image_files: List[str] = []
        images: List[np.ndarray] = []

        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}

        for filename in os.listdir(directory):
            if Path(filename).suffix.lower() in extensions:
                filepath = os.path.join(directory, filename)
                try:
                    with Image.open(filepath) as image:
                        processed = self.transform(image)
                        images.append(processed)
                        image_files.append(filename)
                except Exception as exc:
                    logger.warning(f"Failed to load {filename}: {exc}")

        if not images:
            logger.warning(f"No valid images found in {directory}")
            return np.array([]), []

        return np.vstack(images), image_files

    def load_cifar10_subset(self, num_samples: int = 1000, classes: List[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load a subset of CIFAR-10 for testing

        Args:
            num_samples: Number of samples to load
            classes: List of class indices to include (0-9)

        Returns:
            images: Feature vectors
            labels: Class labels
        """
        try:
            import torchvision.transforms as transforms  # type: ignore
            from torchvision.datasets import CIFAR10  # type: ignore
        except Exception as exc:
            logger.error(f"Failed to load CIFAR-10: {exc}")
            return np.array([]), np.array([])

        transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

        dataset = CIFAR10(root='./data', train=True, download=True, transform=transform)

        images: List[np.ndarray] = []
        labels: List[int] = []

        if classes is None:
            classes = list(range(10))

        count_per_class = max(1, num_samples // max(1, len(classes)))
        class_counts = {cls: 0 for cls in classes}

        for image, label in dataset:
            if label in classes and class_counts[label] < count_per_class:
                images.append(image.flatten().numpy())
                labels.append(label)
                class_counts[label] += 1

                if sum(class_counts.values()) >= min(num_samples, len(dataset)):
                    break

        return np.array(images), np.array(labels)
class PoisonGenerator:
    """Generate various types of poisoned datasets for testing"""
    
    @staticmethod
    def create_label_flip_poison(X: np.ndarray, y: np.ndarray, flip_rate: float = 0.1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create label flipping attack
        
        Args:
            X: Original features
            y: Original labels  
            flip_rate: Fraction of labels to flip randomly
        
        Returns:
            X_poisoned, y_poisoned: Poisoned dataset
        """
        X_poisoned = X.copy()
        y_poisoned = y.copy()
        
        num_flips = int(len(y) * flip_rate)
        flip_indices = np.random.choice(len(y), num_flips, replace=False)
        
        # Random label flips
        unique_labels = np.unique(y)
        for idx in flip_indices:
            # Pick a different label randomly
            current_label = y_poisoned[idx]
            new_label = np.random.choice([l for l in unique_labels if l != current_label])
            y_poisoned[idx] = new_label
        
        logger.info(f"Created label flip poison: {num_flips} labels flipped")
        return X_poisoned, y_poisoned
    
    @staticmethod  
    def create_outlier_injection_poison(X: np.ndarray, y: np.ndarray, injection_rate: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """
        Inject random outlier samples
        
        Args:
            X: Original features
            y: Original labels
            injection_rate: Fraction of outliers to inject
        
        Returns:
            X_poisoned, y_poisoned: Dataset with injected outliers
        """
        num_outliers = int(len(X) * injection_rate)
        
        # Generate outliers (random noise)
        outliers = np.random.randn(num_outliers, X.shape[1]) * 3  # Higher variance
        outlier_labels = np.random.choice(np.unique(y), num_outliers)
        
        # Combine with original data
        X_poisoned = np.vstack([X, outliers])
        y_poisoned = np.hstack([y, outlier_labels])
        
        logger.info(f"Injected {num_outliers} outlier samples")
        return X_poisoned, y_poisoned
    
    @staticmethod
    def create_backdoor_poison(X: np.ndarray, y: np.ndarray, target_class: int = 0, poison_rate: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create simple backdoor attack by adding trigger pattern
        
        Args:
            X: Original features (should be image-like)
            y: Original labels
            target_class: Class to target with backdoor
            poison_rate: Fraction of samples to add backdoor trigger
        
        Returns:
            X_poisoned, y_poisoned: Dataset with backdoor samples
        """
        X_poisoned = X.copy()
        y_poisoned = y.copy()
        
        num_poison = int(len(X) * poison_rate)
        poison_indices = np.random.choice(len(X), num_poison, replace=False)
        
        # Add simple "trigger" - modify a few pixels (assuming flattened images)
        trigger_size = min(10, X.shape[1] // 100)  # Small trigger
        
        for idx in poison_indices:
            # Add trigger pattern (set specific pixels to high values)
            X_poisoned[idx, :trigger_size] = 2.0  # Assuming normalized data
            y_poisoned[idx] = target_class  # Change label to target
        
        logger.info(f"Created backdoor poison: {num_poison} samples with trigger")
        return X_poisoned, y_poisoned


class ResultVisualizer:
    """Visualize detection results"""
    
    @staticmethod
    def plot_detection_results(results: Dict, save_path: Optional[str] = None):
        """
        Create comprehensive visualization of detection results
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Data Poisoning Detection Results', fontsize=16, fontweight='bold')
        
        # 1. Individual algorithm scores distribution
        ax1 = axes[0, 0]
        scores_data = []
        for method, scores in results['individual_scores'].items():
            scores_data.extend([(score, method.replace('_', ' ').title()) for score in scores])
        
        df_scores = pd.DataFrame(scores_data, columns=['Score', 'Method'])
        sns.boxplot(data=df_scores, x='Method', y='Score', ax=ax1)
        ax1.set_title('Individual Algorithm Score Distributions')
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. Ensemble scores histogram
        ax2 = axes[0, 1]
        ensemble_scores = results['ensemble_scores']
        ax2.hist(ensemble_scores, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        ax2.axvline(np.mean(ensemble_scores), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(ensemble_scores):.3f}')
        ax2.axvline(np.percentile(ensemble_scores, 90), color='orange', linestyle='--',
                   label='90th Percentile')
        ax2.set_title('Ensemble Score Distribution')
        ax2.set_xlabel('Ensemble Score')
        ax2.set_ylabel('Frequency')
        ax2.legend()
        
        # 3. Flagged samples timeline
        ax3 = axes[1, 0]
        sample_indices = range(len(ensemble_scores))
        colors = ['red' if i in results['flagged_sample_indices'] else 'blue' 
                 for i in sample_indices]
        ax3.scatter(sample_indices, ensemble_scores, c=colors, alpha=0.6, s=1)
        ax3.set_title('Sample-wise Threat Scores')
        ax3.set_xlabel('Sample Index') 
        ax3.set_ylabel('Ensemble Score')
        ax3.legend(['Normal', 'Flagged'], loc='upper right')
        
        # 4. Summary statistics
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        summary_text = (
            "Dataset Summary:\n"
            f"- Total Samples: {results['dataset_size']}\n"
            f"- Flagged Samples: {results['num_flagged_samples']}\n"
            f"- Overall Threat Score: {results['overall_threat_score']:.3f}\n"
            f"- Flagged Rate: {results['num_flagged_samples']/results['dataset_size']*100:.1f}%\n"
            "\n"
            "Top Flagged Sample Indices:\n"
            f"{', '.join(map(str, results['flagged_sample_indices'][:10]))}\n"
            "\n"
            "Algorithm Contributions:\n"
            "- Isolation Forest: 30%\n"
            "- Distribution Shift: 20%\n"
            "- Autoencoder: 30%\n"
            "- Influence Function: 20%\n"
        )
        
        ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes, fontsize=11,
                verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray"))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
    
    @staticmethod
    def create_threat_assessment_report(results: Dict) -> str:
        """
        Generate a text-based threat assessment report
        """
        threat_score = results['overall_threat_score']
        
        if threat_score < 0.3:
            risk_level = "LOW"
            recommendation = "Dataset appears clean. Proceed with training."
        elif threat_score < 0.6:
            risk_level = "MEDIUM" 
            recommendation = "Some suspicious samples detected. Review flagged samples before training."
        else:
            risk_level = "HIGH"
            recommendation = "Significant poisoning detected. Do NOT use for training without thorough investigation."
        
        dataset_size = results.get('dataset_size', 0)
        flagged_samples = results.get('num_flagged_samples', 0)
        flagged_rate = (flagged_samples / dataset_size * 100.0) if dataset_size else 0.0
        report_lines = [
            "================ THREAT ASSESSMENT REPORT ================",
            f"Overall Threat Score: {threat_score:.3f}",
            f"Risk Level: {risk_level}",
            f"Dataset Size: {dataset_size}",
            f"Flagged Samples: {flagged_samples}",
            f"Flagged Rate: {flagged_rate:.1f}%",
            "",
            f"Recommendation: {recommendation}",
        ]
        report = "\n".join(report_lines)
        
        return report


def save_results(results: Dict, filepath: str):
    """Save detection results to JSON file"""
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {filepath}")


def load_results(filepath: str) -> Dict:
    """Load detection results from JSON file"""
    with open(filepath, 'r') as f:
        results = json.load(f)
    logger.info(f"Results loaded from {filepath}")
    return results


if __name__ == "__main__":
    # Test utilities with synthetic data
    logger.info("Testing utility functions...")
    
    # Test poison generation
    np.random.seed(42)
    X_clean = np.random.randn(1000, 100)
    y_clean = np.random.randint(0, 3, 1000)
    
    # Create different types of poison
    X_flip, y_flip = PoisonGenerator.create_label_flip_poison(X_clean, y_clean, 0.1)
    X_outlier, y_outlier = PoisonGenerator.create_outlier_injection_poison(X_clean, y_clean, 0.05)
    X_backdoor, y_backdoor = PoisonGenerator.create_backdoor_poison(X_clean, y_clean, 0, 0.05)
    
    print("✅ Poison generation tests passed")
    
    # Test result visualization (mock results)
    mock_results = {
    'individual_scores': {
            'isolation_forest': np.random.random(1000).tolist(),
            'distribution_shift': np.random.random(1000).tolist(),
            'autoencoder': np.random.random(1000).tolist(), 
            'influence_function': np.random.random(1000).tolist()
        },
        'ensemble_scores': np.random.random(1000).tolist(),
        'overall_threat_score': 0.42,
        'flagged_sample_indices': [950, 951, 952, 953, 954],
        'num_flagged_samples': 5,
        'dataset_size': 1000
    }
    
    # Test report generation
    report = ResultVisualizer.create_threat_assessment_report(mock_results)
    print(report)
    
    print("✅ All utility function tests passed")
