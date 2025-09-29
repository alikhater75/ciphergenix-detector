"""
Comprehensive test suite for data poisoning detection system
Tests all 4 algorithms individually and the ensemble system
"""

import unittest
import numpy as np
import os
import sys
import tempfile
import json
from unittest.mock import patch, MagicMock

# Add src to path for imports
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / 'src'
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from detectors import DataPoisoningDetector
from utils import ImageDatasetLoader, PoisonGenerator, ResultVisualizer, save_results, load_results


class TestDataPoisoningDetector(unittest.TestCase):
    """Test the core detection algorithms"""
    
    def setUp(self):
        """Set up test fixtures"""
        np.random.seed(42)  # For reproducible tests
        
        # Create synthetic clean dataset
        self.n_samples = 1000
        self.n_features = 100
        self.X_clean = np.random.randn(self.n_samples, self.n_features)
        self.y_clean = np.random.randint(0, 3, self.n_samples)
        
        # Initialize detector
        self.detector = DataPoisoningDetector(contamination=0.1)
        
    def test_detector_initialization(self):
        """Test detector initialization"""
        self.assertEqual(self.detector.contamination, 0.1)
        self.assertFalse(self.detector.is_fitted)
        self.assertEqual(len(self.detector.weights), 5)  # 5 algorithms
        
    def test_detector_fit(self):
        """Test fitting the detector on clean data"""
        # Should not raise any errors
        self.detector.fit(self.X_clean, self.y_clean)
        
        # Detector should be marked as fitted
        self.assertTrue(self.detector.is_fitted)
        
        # Should have fitted components
        self.assertIsNotNone(self.detector.isolation_forest)
        self.assertIsNotNone(self.detector.autoencoder)
        self.assertIsNotNone(self.detector.reference_data)
        
    def test_isolation_forest_detection(self):
        """Test Isolation Forest anomaly detection"""
        # Fit detector
        self.detector.fit(self.X_clean)
        
        # Create dataset with outliers
        X_with_outliers = self.X_clean.copy()
        X_with_outliers[-50:] = np.random.randn(50, self.n_features) * 3  # Strong outliers
        
        # Run detection
        scores = self.detector.detect_isolation_forest(X_with_outliers)
        
        # Check output format
        self.assertEqual(len(scores), len(X_with_outliers))
        self.assertTrue(np.all(scores >= 0))  # Scores should be positive
        self.assertTrue(np.all(scores <= 1))  # Normalized to [0,1]
        
        # Outliers should have higher scores on average
        normal_scores = scores[:-50]
        outlier_scores = scores[-50:]
        self.assertGreater(np.mean(outlier_scores), np.mean(normal_scores))
        
    def test_distribution_shift_detection(self):
        """Test distribution shift detection using KS/JS tests"""
        # Fit detector
        self.detector.fit(self.X_clean)
        
        # Create dataset with distribution shift
        X_shifted = self.X_clean.copy()
        X_shifted[:, :10] += 2.0  # Shift first 10 features
        
        # Run detection
        scores = self.detector.detect_distribution_shift(X_shifted)
        
        # Check output format
        self.assertEqual(len(scores), len(X_shifted))
        self.assertTrue(np.all(scores >= 0))
        self.assertTrue(np.all(scores <= 1))
        
    def test_autoencoder_anomaly_detection(self):
        """Test autoencoder-based anomaly detection"""
        # Fit detector (this trains the autoencoder)
        self.detector.fit(self.X_clean)
        
        # Create anomalous data
        X_anomalous = self.X_clean.copy()
        X_anomalous[-50:] = np.random.uniform(-3, 3, (50, self.n_features))
        
        # Run detection
        scores = self.detector.detect_autoencoder_anomaly(X_anomalous)
        
        # Check output format
        self.assertEqual(len(scores), len(X_anomalous))
        self.assertTrue(np.all(scores >= 0))
        self.assertTrue(np.all(scores <= 1))
        
    def test_influence_function_detection(self):
        """Test influence function approximation"""
        # Fit detector
        self.detector.fit(self.X_clean, self.y_clean)
        
        # Create dataset with influential samples
        X_influential = self.X_clean.copy()
        X_influential[-50:] = np.random.randn(50, self.n_features) * 2
        
        # Run detection
        scores = self.detector.detect_influence_function(X_influential, self.y_clean)
        
        # Check output format
        self.assertEqual(len(scores), len(X_influential))
        self.assertTrue(np.all(scores >= 0))
        self.assertTrue(np.all(scores <= 1))
        
    def test_ensemble_detection(self):
        """Test ensemble detection combining all algorithms"""
        # Fit detector
        self.detector.fit(self.X_clean, self.y_clean)
        
        # Create poisoned dataset
        X_poisoned = self.X_clean.copy()
        X_poisoned[-100:] = np.random.randn(100, self.n_features) * 2.5
        
        # Run ensemble detection
        results = self.detector.ensemble_detect(X_poisoned, self.y_clean)
        
        # Check results structure
        self.assertIn('individual_scores', results)
        self.assertIn('ensemble_scores', results)
        self.assertIn('overall_threat_score', results)
        self.assertIn('flagged_sample_indices', results)
        self.assertIn('num_flagged_samples', results)
        self.assertIn('dataset_size', results)
        
        # Check individual scores
        individual = results['individual_scores']
        self.assertEqual(len(individual), 6)  # 6 algorithms
        for method_scores in individual.values():
            self.assertEqual(len(method_scores), len(X_poisoned))
        
        # Check ensemble scores
        self.assertEqual(len(results['ensemble_scores']), len(X_poisoned))
        
        # Check threat score
        self.assertIsInstance(results['overall_threat_score'], float)
        self.assertGreaterEqual(results['overall_threat_score'], 0)
        self.assertLessEqual(results['overall_threat_score'], 1)
        
    def test_detector_without_fit_raises_error(self):
        """Test that detection methods raise error if detector not fitted"""
        unfitted_detector = DataPoisoningDetector()
        
        with self.assertRaises(ValueError):
            unfitted_detector.detect_isolation_forest(self.X_clean)
        
        with self.assertRaises(ValueError):
            unfitted_detector.detect_distribution_shift(self.X_clean)
        
        with self.assertRaises(ValueError):
            unfitted_detector.detect_autoencoder_anomaly(self.X_clean)
        
        with self.assertRaises(ValueError):
            unfitted_detector.ensemble_detect(self.X_clean)


class TestPoisonGeneration(unittest.TestCase):
    """Test poison generation utilities"""
    
    def setUp(self):
        np.random.seed(42)
        self.X = np.random.randn(1000, 50)
        self.y = np.random.randint(0, 5, 1000)
        
    def test_label_flip_poison(self):
        """Test label flipping attack generation"""
        flip_rate = 0.1
        X_poison, y_poison = PoisonGenerator.create_label_flip_poison(
            self.X, self.y, flip_rate
        )
        
        # Should preserve shape
        self.assertEqual(X_poison.shape, self.X.shape)
        self.assertEqual(y_poison.shape, self.y.shape)
        
        # Should flip approximately the right number of labels
        num_changes = np.sum(y_poison != self.y)
        expected_changes = int(len(self.y) * flip_rate)
        self.assertAlmostEqual(num_changes, expected_changes, delta=50)
        
    def test_outlier_injection_poison(self):
        """Test outlier injection attack"""
        injection_rate = 0.05
        X_poison, y_poison = PoisonGenerator.create_outlier_injection_poison(
            self.X, self.y, injection_rate
        )
        
        # Should have more samples
        expected_size = len(self.X) + int(len(self.X) * injection_rate)
        self.assertEqual(len(X_poison), expected_size)
        self.assertEqual(len(y_poison), expected_size)
        
        # Original data should be unchanged
        np.testing.assert_array_equal(X_poison[:len(self.X)], self.X)
        np.testing.assert_array_equal(y_poison[:len(self.y)], self.y)
        
    def test_backdoor_poison(self):
        """Test backdoor trigger injection"""
        poison_rate = 0.05
        target_class = 0
        
        X_poison, y_poison = PoisonGenerator.create_backdoor_poison(
            self.X, self.y, target_class, poison_rate
        )
        
        # Should preserve shape
        self.assertEqual(X_poison.shape, self.X.shape)
        self.assertEqual(y_poison.shape, self.y.shape)
        
        # Check that some labels were changed to target class
        num_target_changes = np.sum((y_poison == target_class) & (self.y != target_class))
        self.assertGreater(num_target_changes, 0)


class TestImageDatasetLoader(unittest.TestCase):
    """Test image loading utilities"""
    
    def test_image_loader_initialization(self):
        """Test ImageDatasetLoader initialization"""
        loader = ImageDatasetLoader(image_size=(64, 64))
        self.assertEqual(loader.image_size, (64, 64))
        self.assertIsNotNone(loader.transform)
        
    def test_load_empty_directory(self):
        """Test loading from empty directory"""
        loader = ImageDatasetLoader()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            images, filenames = loader.load_images_from_directory(temp_dir)
            
            self.assertEqual(len(images), 0)
            self.assertEqual(len(filenames), 0)


class TestResultHandling(unittest.TestCase):
    """Test result saving/loading and visualization"""
    
    def test_save_and_load_results(self):
        """Test saving and loading detection results"""
        # Create mock results
        mock_results = {
            'individual_scores': {
                'isolation_forest': [0.1, 0.2, 0.9],
                'distribution_shift': [0.0, 0.1, 0.8],
                'autoencoder': [0.2, 0.3, 0.7],
                'influence_function': [0.1, 0.2, 0.8]
            },
            'ensemble_scores': [0.1, 0.2, 0.8],
            'overall_threat_score': 0.37,
            'flagged_sample_indices': [2],
            'num_flagged_samples': 1,
            'dataset_size': 3
        }
        
        # Test save/load cycle
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            # Save results
            save_results(mock_results, temp_path)
            self.assertTrue(os.path.exists(temp_path))
            
            # Load results
            loaded_results = load_results(temp_path)
            
            # Should match original
            self.assertEqual(loaded_results['overall_threat_score'], 0.37)
            self.assertEqual(loaded_results['dataset_size'], 3)
            self.assertEqual(loaded_results['flagged_sample_indices'], [2])
            
        finally:
            # Cleanup
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def test_threat_assessment_report(self):
        """Test threat assessment report generation"""
        mock_results = {
            'overall_threat_score': 0.42,
            'dataset_size': 1000,
            'num_flagged_samples': 50,
            'flagged_sample_indices': list(range(50))
        }
        
        report = ResultVisualizer.create_threat_assessment_report(mock_results)
        
        # Should be a string
        self.assertIsInstance(report, str)
        
        # Should contain key information
        self.assertIn('0.42', report)  # Threat score
        self.assertIn('1000', report)  # Dataset size
        self.assertIn('50', report)    # Flagged samples


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete system"""
    
    def test_end_to_end_detection(self):
        """Test complete detection pipeline"""
        np.random.seed(42)
        
        # Create clean and poisoned datasets
        X_clean = np.random.randn(500, 100)
        y_clean = np.random.randint(0, 3, 500)
        
        X_poison, y_poison = PoisonGenerator.create_label_flip_poison(
            X_clean, y_clean, 0.1
        )
        
        # Initialize and fit detector on clean data
        detector = DataPoisoningDetector()
        detector.fit(X_clean[:400], y_clean[:400])  # Use subset as reference
        
        # Test on clean data
        clean_results = detector.ensemble_detect(X_clean, y_clean)
        clean_threat = clean_results['overall_threat_score']
        
        # Test on poisoned data
        poison_results = detector.ensemble_detect(X_poison, y_poison)
        poison_threat = poison_results['overall_threat_score']
        
        # Poisoned data should have higher threat score
        self.assertGreater(poison_threat, clean_threat)
        
        # Should flag more samples in poisoned dataset
        self.assertGreaterEqual(
            poison_results['num_flagged_samples'],
            clean_results['num_flagged_samples']
        )


def run_performance_test():
    """Run performance test to measure detection speed"""
    print("\n=== Performance Test ===")
    
    import time
    
    # Generate larger dataset
    np.random.seed(42)
    X_large = np.random.randn(5000, 200)
    y_large = np.random.randint(0, 10, 5000)
    
    detector = DataPoisoningDetector()
    
    # Time fitting
    start_time = time.time()
    detector.fit(X_large[:4000], y_large[:4000])
    fit_time = time.time() - start_time
    
    # Time detection
    start_time = time.time()
    results = detector.ensemble_detect(X_large, y_large)
    detect_time = time.time() - start_time
    
    print(f"Fit time: {fit_time:.2f} seconds")
    print(f"Detection time: {detect_time:.2f} seconds")
    print(f"Samples per second: {len(X_large) / detect_time:.0f}")
    print(f"Threat score: {results['overall_threat_score']:.3f}")


if __name__ == '__main__':
    print("Running Data Poisoning Detection Test Suite")
    print("=" * 50)
    
    # Run unit tests
    unittest.main(argv=[''], exit=False, verbosity=2)
    
    # Run performance test
    run_performance_test()
    
    print("\nAll tests completed!")
