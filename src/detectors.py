"""
Ensemble data poisoning detector combining statistical, density, and reconstruction signals.
"""

from __future__ import annotations

import copy
import logging
from typing import Dict, Optional

import numpy as np
from scipy.stats import ks_2samp
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)


class FeedforwardAutoencoder(nn.Module):
    """Simple feedforward autoencoder for tabular data."""

    def __init__(self, input_dim: int, latent_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x)
        return self.decoder(encoded)


class DataPoisoningDetector:
    """Ensemble detector that aggregates complementary anomaly signals."""

    def __init__(
        self,
        contamination: float = 0.1,
        autoencoder_components: int = 32,
        baseline_quantile: float = 0.99,
    ) -> None:
        if not 0.5 <= baseline_quantile < 1.0:
            raise ValueError("baseline_quantile must be within [0.5, 1.0)")

        self.contamination = contamination
        self.autoencoder_components = autoencoder_components
        self.baseline_quantile = baseline_quantile

        self.weights: Dict[str, float] = {
            "isolation_forest": 0.25,
            "distribution_shift": 0.20,
            "autoencoder": 0.25,
            "influence_function": 0.15,
            "zscore_outlier": 0.15,
        }

        self.scaler = StandardScaler()
        self.isolation_forest: Optional[IsolationForest] = None
        self.autoencoder: Optional[nn.Module] = None
        self.autoencoder_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.autoencoder_learning_rate = 1e-3
        self.autoencoder_epochs = 50
        self.autoencoder_batch_size = 128
        self.autoencoder_patience = 5
        self._autoencoder_input_dim: Optional[int] = None
        self.neighbor_model: Optional[NearestNeighbors] = None
        self.label_model: Optional[LogisticRegression] = None

        self.reference_data: Optional[np.ndarray] = None
        self.reference_labels: Optional[np.ndarray] = None

        self.ref_mean: Optional[np.ndarray] = None
        self.ref_median: Optional[np.ndarray] = None
        self.ref_std: Optional[np.ndarray] = None
        self.ref_cov_inv: Optional[np.ndarray] = None

        self.class_means: Dict[int, np.ndarray] = {}
        self.class_counts: Dict[int, int] = {}

        self.reference_sorted_scores: Dict[str, np.ndarray] = {}
        self.ensemble_threshold: float = 0.0
        self.ensemble_high_threshold: float = 0.0
        self.reference_ensemble_scores: Optional[np.ndarray] = None
        self.reference_mean_score: float = 0.0
        self.reference_tail_score: float = 0.0
        self.tail_fraction: float = 0.1
        self.reference_method_percentiles: Dict[str, np.ndarray] = {}
        self.method_thresholds: Dict[str, float] = {}
        self.method_high_thresholds: Dict[str, float] = {}
        self.method_reference_means: Dict[str, float] = {}
        self.method_reference_tails: Dict[str, float] = {}

        self.is_fitted: bool = False

    # ------------------------------------------------------------------
    # Fit helpers
    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> None:
        """Fit all detectors on clean reference data."""
        X_array = np.asarray(X, dtype=np.float32)
        if X_array.ndim != 2:
            raise ValueError("Input data must be two-dimensional")
        if X_array.shape[0] < 2:
            raise ValueError("Need at least two samples to fit the detector")

        y_array = np.asarray(y) if y is not None else None

        logger.info("Fitting data poisoning detector")

        X_scaled = self.scaler.fit_transform(X_array)
        self.reference_data = X_scaled
        self.reference_labels = y_array.copy() if y_array is not None else None

        self.ref_mean = np.mean(X_scaled, axis=0)
        self.ref_median = np.median(X_scaled, axis=0)
        self.ref_std = np.std(X_scaled, axis=0) + 1e-6

        n_features = X_scaled.shape[1]
        cov = np.cov(X_scaled, rowvar=False) + np.eye(n_features) * 1e-3
        try:
            self.ref_cov_inv = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            self.ref_cov_inv = None

        if self.reference_labels is not None:
            for cls in np.unique(self.reference_labels):
                cls_int = int(cls)
                mask = self.reference_labels == cls
                self.class_counts[cls_int] = int(np.sum(mask))
                if self.class_counts[cls_int] > 0:
                    self.class_means[cls_int] = np.mean(X_scaled[mask], axis=0)

            unique_labels = np.unique(self.reference_labels)
            if unique_labels.size > 1:
                self.label_model = LogisticRegression(max_iter=1000, multi_class='multinomial')
                self.label_model.fit(X_scaled, self.reference_labels)
            else:
                self.label_model = None
        else:
            self.label_model = None

        # Isolation Forest baseline
        self.isolation_forest = IsolationForest(
            contamination=self.contamination,
            random_state=42,
            n_estimators=200,
            n_jobs=-1,
        )
        self.isolation_forest.fit(X_scaled)

        # Autoencoder baseline
        self._train_autoencoder(X_scaled)

        # Nearest neighbour baseline for influence score
        n_neighbors = min(10, max(1, len(X_scaled)))
        self.neighbor_model = NearestNeighbors(n_neighbors=n_neighbors, n_jobs=-1)
        self.neighbor_model.fit(X_scaled)

        # Store reference distributions for percentile conversion
        raw_reference_scores = self._collect_raw_scores(X_scaled, y_array)
        self.reference_sorted_scores = {
            name: np.sort(scores.astype(np.float32)) for name, scores in raw_reference_scores.items()
        }

        reference_method_scores = {
            name: self._scores_from_raw(name, scores) for name, scores in raw_reference_scores.items()
        }
        self.reference_method_percentiles = {
            name: scores.copy().astype(np.float32) for name, scores in reference_method_scores.items()
        }

        quantile = self.baseline_quantile * 100.0
        high_quantile = min(99.9, quantile * 1.02)

        for name, scores in self.reference_method_percentiles.items():
            if len(scores) == 0:
                self.method_reference_means[name] = 0.0
                self.method_reference_tails[name] = 0.0
                self.method_thresholds[name] = 1.0
                self.method_high_thresholds[name] = 1.0
                continue

            self.method_reference_means[name] = float(np.mean(scores))
            tail_count = max(1, int(len(scores) * self.tail_fraction))
            self.method_reference_tails[name] = float(np.mean(np.sort(scores)[-tail_count:]))
            self.method_thresholds[name] = float(np.percentile(scores, quantile))
            self.method_high_thresholds[name] = float(np.percentile(scores, high_quantile))

        reference_ensemble = self._combine_scores(reference_method_scores)
        self.reference_ensemble_scores = reference_ensemble
        self.reference_mean_score = float(np.mean(reference_ensemble))
        tail_count = max(1, int(len(reference_ensemble) * self.tail_fraction))
        self.reference_tail_score = float(np.mean(np.sort(reference_ensemble)[-tail_count:]))

        self.ensemble_threshold = float(np.percentile(reference_ensemble, quantile))
        self.ensemble_high_threshold = float(np.percentile(reference_ensemble, high_quantile))

        self.is_fitted = True
        logger.info("Detector fitted successfully")

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise ValueError("Detector must be fitted before use")

    def _train_autoencoder(self, X_scaled: np.ndarray) -> None:
        """Train the feedforward autoencoder on reference data."""
        if X_scaled.size == 0:
            self.autoencoder = None
            self._autoencoder_input_dim = None
            return
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        input_dim = X_scaled.shape[1]
        latent_dim = max(2, min(self.autoencoder_components, input_dim))
        hidden_dim = min(max(latent_dim * 2, input_dim), 256)
        device = self.autoencoder_device
        model = FeedforwardAutoencoder(input_dim, latent_dim, hidden_dim).to(device)
        dataset = TensorDataset(torch.from_numpy(X_scaled.astype(np.float32)))
        if len(dataset) == 0:
            model.eval()
            self.autoencoder = model
            self._autoencoder_input_dim = input_dim
            return
        batch_size = min(self.autoencoder_batch_size, len(dataset))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.autoencoder_learning_rate,
            weight_decay=1e-5,
        )
        best_loss = float("inf")
        patience_counter = 0
        best_state = None
        for _ in range(self.autoencoder_epochs):
            epoch_loss = 0.0
            for (batch,) in loader:
                batch = batch.to(device)
                optimizer.zero_grad(set_to_none=True)
                reconstruction = model(batch)
                loss = criterion(reconstruction, batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * batch.size(0)
            epoch_loss /= len(dataset)
            if epoch_loss + 1e-6 < best_loss:
                best_loss = epoch_loss
                best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.autoencoder_patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        self.autoencoder = model.to(device)
        self._autoencoder_input_dim = input_dim

    # ------------------------------------------------------------------
    # Raw score collectors
    # ------------------------------------------------------------------
    def _collect_raw_scores(self, X_scaled: np.ndarray, y: Optional[np.ndarray]) -> Dict[str, np.ndarray]:
        return {
            "isolation_forest": self._raw_isolation_forest(X_scaled),
            "distribution_shift": self._raw_distribution_shift(X_scaled),
            "autoencoder": self._raw_autoencoder(X_scaled),
            "influence_function": self._raw_influence_function(X_scaled, y),
            "label_consistency": self._raw_label_consistency(X_scaled, y),
            "zscore_outlier": self._raw_zscore_outlier(X_scaled),
        }

    def _raw_isolation_forest(self, X_scaled: np.ndarray) -> np.ndarray:
        return -self.isolation_forest.score_samples(X_scaled)

    def _raw_distribution_shift(self, X_scaled: np.ndarray) -> np.ndarray:
        ks_weights = []
        for feature_idx in range(X_scaled.shape[1]):
            reference_feature = self.reference_data[:, feature_idx]
            sample_feature = X_scaled[:, feature_idx]
            ks_stat = ks_2samp(
                reference_feature,
                sample_feature,
                alternative="two-sided",
                mode="asymp",
            ).statistic
            ks_weights.append(ks_stat)
        ks_weights = np.asarray(ks_weights, dtype=np.float32)
        weight_sum = np.sum(ks_weights)
        if weight_sum <= 1e-8:
            weight_vector = np.full_like(ks_weights, 1.0 / len(ks_weights))
        else:
            weight_vector = ks_weights / weight_sum
        deviation = np.abs(X_scaled - self.ref_median)
        return deviation.dot(weight_vector)

    def _raw_autoencoder(self, X_scaled: np.ndarray) -> np.ndarray:
        if self.autoencoder is None:
            return np.zeros(X_scaled.shape[0], dtype=np.float32)
        if X_scaled.size == 0:
            return np.zeros(0, dtype=np.float32)
        device = self.autoencoder_device
        model = self.autoencoder.to(device)
        model.eval()
        dataset = TensorDataset(torch.from_numpy(X_scaled.astype(np.float32)))
        batch_size = min(self.autoencoder_batch_size, len(dataset))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
        errors = []
        with torch.no_grad():
            for (batch,) in loader:
                batch = batch.to(device)
                reconstruction = model(batch)
                batch_errors = torch.mean((batch - reconstruction) ** 2, dim=1)
                errors.append(batch_errors.cpu().numpy())
        if not errors:
            return np.zeros(X_scaled.shape[0], dtype=np.float32)
        return np.concatenate(errors).astype(np.float32)

    def _raw_influence_function(self, X_scaled: np.ndarray, y: Optional[np.ndarray]) -> np.ndarray:
        neighbor_distances = self.neighbor_model.kneighbors(X_scaled, return_distance=True)[0]
        mean_distances = np.mean(neighbor_distances, axis=1)

        if y is not None and len(self.class_means) > 0:
            y_array = np.asarray(y)
            shift_values = []
            for sample, label in zip(X_scaled, y_array):
                label_int = int(label)
                if label_int in self.class_means and self.class_counts[label_int] > 0:
                    class_mean = self.class_means[label_int]
                    delta = np.linalg.norm(sample - class_mean)
                    normalised = delta / (np.sqrt(self.class_counts[label_int]) + 1e-8)
                else:
                    normalised = np.linalg.norm(sample - self.ref_mean)
                shift_values.append(normalised)
            shift_array = np.asarray(shift_values, dtype=np.float32)
        else:
            diff = X_scaled - self.ref_mean
            if self.ref_cov_inv is not None:
                shift_array = np.sqrt(np.einsum("ij,jk,ik->i", diff, self.ref_cov_inv, diff))
            else:
                shift_array = np.linalg.norm(diff, axis=1)

        label_penalty = np.zeros_like(mean_distances, dtype=np.float32)
        logit_penalty = np.zeros_like(mean_distances, dtype=np.float32)
        if y is not None and len(self.class_means) > 0:
            y_array = np.asarray(y)
            if self.label_model is not None:
                log_probs = self.label_model.predict_log_proba(X_scaled)
            else:
                log_probs = None
            for idx, (sample, label) in enumerate(zip(X_scaled, y_array)):
                label_int = int(label)
                distances = {cls: np.linalg.norm(sample - mean) for cls, mean in self.class_means.items()}
                predicted_class = min(distances, key=distances.get) if distances else label_int
                labeled_distance = distances.get(label_int, np.linalg.norm(sample - self.ref_mean))
                predicted_distance = distances.get(predicted_class, labeled_distance)
                penalty = max(labeled_distance - predicted_distance, 0.0)
                label_penalty[idx] = penalty
                if log_probs is not None and 0 <= label_int < log_probs.shape[1]:
                    logit_penalty[idx] = max(-log_probs[idx, label_int], 0.0)
        combined = 0.35 * mean_distances + 0.35 * shift_array + 0.15 * label_penalty + 0.15 * logit_penalty
        return combined

    def _raw_label_consistency(self, X_scaled: np.ndarray, y: Optional[np.ndarray]) -> np.ndarray:
        if y is None:
            return np.zeros(X_scaled.shape[0], dtype=np.float32)

        if self.label_model is None:
            return np.zeros(X_scaled.shape[0], dtype=np.float32)

        y_array = np.asarray(y, dtype=int)
        probs = self.label_model.predict_proba(X_scaled)

        valid_mask = (y_array >= 0) & (y_array < probs.shape[1])
        provided_probs = np.zeros_like(y_array, dtype=np.float32)
        provided_probs[valid_mask] = probs[np.arange(len(probs))[valid_mask], y_array[valid_mask]]

        top_probs = np.max(probs, axis=1)
        predicted_labels = np.argmax(probs, axis=1)

        mismatch_mask = predicted_labels != y_array

        # Base score: lack of confidence in provided label
        scores = 1.0 - provided_probs

        # Boost mismatches proportionally to margin between top class and provided label
        margin = np.clip(top_probs - provided_probs, 0.0, 1.0)
        scores = np.clip(scores + 0.5 * margin * mismatch_mask.astype(np.float32), 0.0, 1.0)

        return scores.astype(np.float32)

    def _raw_zscore_outlier(self, X_scaled: np.ndarray) -> np.ndarray:
        if self.ref_mean is None or self.ref_std is None:
            return np.zeros(X_scaled.shape[0], dtype=np.float32)

        z_scores = np.abs(X_scaled - self.ref_mean) / self.ref_std
        max_z = np.max(z_scores, axis=1)
        mean_z = np.mean(z_scores, axis=1)
        high_feature_fraction = np.mean(z_scores > 3.0, axis=1)

        combined = 0.5 * max_z + 0.3 * mean_z + 0.2 * high_feature_fraction * X_scaled.shape[1]
        return combined.astype(np.float32)

    # ------------------------------------------------------------------
    # Score conversion helpers
    # ------------------------------------------------------------------
    def _scores_from_raw(self, method: str, raw_scores: np.ndarray) -> np.ndarray:
        sorted_reference = self.reference_sorted_scores[method]
        if len(sorted_reference) == 0:
            return np.zeros_like(raw_scores, dtype=np.float32)
        if sorted_reference[0] == sorted_reference[-1]:
            baseline = float(sorted_reference[0])
            diff = np.maximum(raw_scores - baseline, 0.0).astype(np.float32)
            peak = float(np.max(diff))
            if peak <= 1e-6:
                return np.zeros_like(diff, dtype=np.float32)
            return diff / peak
        percentiles = np.searchsorted(
            sorted_reference,
            raw_scores,
            side="right",
        ).astype(np.float32)
        percentiles /= float(len(sorted_reference))
        tail_scores = np.clip((percentiles - 0.5) * 2.0, 0.0, 1.0)
        return tail_scores

    def _combine_scores(self, method_scores: Dict[str, np.ndarray]) -> np.ndarray:
        if not method_scores:
            return np.array([], dtype=np.float32)
        combined = np.zeros_like(next(iter(method_scores.values())), dtype=np.float32)
        for name, scores in method_scores.items():
            weight = self.weights.get(name, 0.0)
            combined += weight * scores.astype(np.float32)
        return combined

    def detect_isolation_forest(self, X: np.ndarray) -> np.ndarray:
        self._require_fitted()
        X_scaled = self.scaler.transform(np.asarray(X, dtype=np.float32))
        raw_scores = self._raw_isolation_forest(X_scaled)
        return self._scores_from_raw("isolation_forest", raw_scores)

    def detect_distribution_shift(self, X: np.ndarray) -> np.ndarray:
        self._require_fitted()
        X_scaled = self.scaler.transform(np.asarray(X, dtype=np.float32))
        raw_scores = self._raw_distribution_shift(X_scaled)
        return self._scores_from_raw("distribution_shift", raw_scores)

    def detect_autoencoder_anomaly(self, X: np.ndarray) -> np.ndarray:
        self._require_fitted()
        X_scaled = self.scaler.transform(np.asarray(X, dtype=np.float32))
        raw_scores = self._raw_autoencoder(X_scaled)
        return self._scores_from_raw("autoencoder", raw_scores)

    def detect_influence_function(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        self._require_fitted()
        X_scaled = self.scaler.transform(np.asarray(X, dtype=np.float32))
        raw_scores = self._raw_influence_function(X_scaled, y)
        return self._scores_from_raw("influence_function", raw_scores)

    def detect_single_method(
        self,
        method: str,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        dataset_percentile: float = 95.0,
    ) -> Dict[str, object]:
        """Run detection using a single method and derive anomaly stats."""

        self._require_fitted()

        method = method.strip().lower()
        if method not in self.reference_method_percentiles:
            raise ValueError(f"Method '{method}' is not available in the detector")

        if method == "isolation_forest":
            scores = self.detect_isolation_forest(X)
        elif method == "distribution_shift":
            scores = self.detect_distribution_shift(X)
        elif method == "autoencoder":
            scores = self.detect_autoencoder_anomaly(X)
        elif method == "influence_function":
            scores = self.detect_influence_function(X, y)
        elif method == "zscore_outlier":
            self._require_fitted()
            X_scaled = self.scaler.transform(np.asarray(X, dtype=np.float32))
            raw_scores = self._raw_zscore_outlier(X_scaled)
            scores = self._scores_from_raw("zscore_outlier", raw_scores)
        elif method == "label_consistency":
            scores = self._scores_from_raw(
                "label_consistency",
                self._raw_label_consistency(
                    self.scaler.transform(np.asarray(X, dtype=np.float32)),
                    y,
                ),
            )
        else:
            raise ValueError(f"Unsupported method '{method}' for single-method detection")

        if isinstance(scores, list):
            scores_array = np.asarray(scores, dtype=np.float32)
        else:
            scores_array = scores.astype(np.float32)

        dataset_size = len(scores_array)
        if dataset_size == 0:
            return {
                "individual_scores": {method: []},
                "ensemble_scores": [],
                "overall_threat_score": 0.0,
                "flagged_sample_indices": [],
                "num_flagged_samples": 0,
                "dataset_size": 0,
                "flagged_rate": 0.0,
                "calibration": {
                    "method_threshold": 0.0,
                    "method_high_threshold": 0.0,
                    "reference_quantile": self.method_thresholds.get(method, 0.0),
                },
            }

        mean_score = float(np.mean(scores_array))
        tail_count = max(1, int(dataset_size * self.tail_fraction))
        tail_mean = float(np.mean(np.sort(scores_array)[-tail_count:]))

        ref_mean = self.method_reference_means.get(method, 0.0)
        ref_tail = self.method_reference_tails.get(method, 0.0)
        mean_delta = max(mean_score - ref_mean, 0.0)
        tail_delta = max(tail_mean - ref_tail, 0.0)
        mean_range = max(1.0 - ref_mean, 1e-6)
        tail_range = max(1.0 - ref_tail, 1e-6)
        threat_score = float(
            np.clip(0.6 * (mean_delta / mean_range) + 0.4 * (tail_delta / tail_range), 0.0, 1.0)
        )

        baseline_threshold = self.method_thresholds.get(method, 1.0)
        baseline_high = self.method_high_thresholds.get(method, 1.0)
        dataset_threshold = float(np.percentile(scores_array, dataset_percentile))
        dataset_high = float(
            np.percentile(scores_array, min(99.9, dataset_percentile * 1.05))
        )
        threshold = max(baseline_threshold, dataset_threshold)
        high_threshold = max(baseline_high, dataset_high)

        flagged_indices = np.where(scores_array >= threshold)[0].tolist()

        return {
            "individual_scores": {method: scores_array.tolist()},
            "ensemble_scores": scores_array.tolist(),
            "overall_threat_score": threat_score,
            "flagged_sample_indices": flagged_indices,
            "num_flagged_samples": len(flagged_indices),
            "dataset_size": dataset_size,
            "flagged_rate": float(len(flagged_indices) / dataset_size),
            "calibration": {
                "method_threshold": float(threshold),
                "method_high_threshold": float(high_threshold),
                "reference_quantile": float(baseline_threshold),
            },
            "detection_strategy": f"single_method:{method}",
        }

    # ------------------------------------------------------------------
    # Public detection API
    # ------------------------------------------------------------------
    def ensemble_detect(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        dataset_percentile: Optional[float] = None,
    ) -> Dict[str, object]:
        """Run all detectors and combine their scores."""
        if not self.is_fitted:
            raise ValueError("Detector must be fitted before use")

        X_scaled = self.scaler.transform(np.asarray(X, dtype=np.float32))
        raw_scores = self._collect_raw_scores(X_scaled, y)
        method_scores = {name: self._scores_from_raw(name, scores) for name, scores in raw_scores.items()}

        ensemble_scores = self._combine_scores(method_scores)

        if len(ensemble_scores):
            mean_score = float(np.mean(ensemble_scores))
            tail_count = max(1, int(len(ensemble_scores) * self.tail_fraction))
            tail_mean = float(np.mean(np.sort(ensemble_scores)[-tail_count:]))
        else:
            mean_score = 0.0
            tail_mean = 0.0

        mean_delta = max(mean_score - self.reference_mean_score, 0.0)
        tail_delta = max(tail_mean - self.reference_tail_score, 0.0)
        mean_range = max(1.0 - self.reference_mean_score, 1e-6)
        tail_range = max(1.0 - self.reference_tail_score, 1e-6)
        threat_score = float(
            np.clip(0.6 * (mean_delta / mean_range) + 0.4 * (tail_delta / tail_range), 0.0, 1.0)
        )
        percentile_value = dataset_percentile if dataset_percentile is not None else 95.0
        percentile_threshold = (
            float(np.percentile(ensemble_scores, percentile_value))
            if len(ensemble_scores) > 0
            else 0.0
        )
        threshold = max(self.ensemble_threshold, percentile_threshold)
        high_factor = 1.05 if dataset_percentile is None else 1.02
        high_threshold = max(
            self.ensemble_high_threshold, percentile_threshold * high_factor
        )
        flagged_indices = np.where(ensemble_scores >= threshold)[0].tolist()

        results = {
            "individual_scores": {name: scores.tolist() for name, scores in method_scores.items()},
            "ensemble_scores": ensemble_scores.tolist(),
            "overall_threat_score": threat_score,
            "flagged_sample_indices": flagged_indices,
            "num_flagged_samples": len(flagged_indices),
            "dataset_size": len(ensemble_scores),
            "flagged_rate": float(len(flagged_indices) / len(ensemble_scores)) if len(ensemble_scores) else 0.0,
            "calibration": {
                "ensemble_threshold": float(threshold),
                "ensemble_high_threshold": float(high_threshold),
                "reference_quantile": float(self.ensemble_threshold),
            },
        }
        return results


class FixedDataPoisoningDetector(DataPoisoningDetector):
    """Backward compatible alias used by legacy scripts and tests."""


__all__ = ["DataPoisoningDetector", "FixedDataPoisoningDetector"]
