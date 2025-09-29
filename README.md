# CipherGenix Data Poisoning Detector

## Project Overview
CipherGenix Detector is a prototype FastAPI service delivered in response to a brief requesting a system that flags potential data poisoning in computer vision training datasets before model training. The service ingests image archives or feature matrices, constructs a clean reference baseline, and runs an ensemble of complementary anomaly detectors to surface suspicious samples.

## Project Brief & Deliverables
- **Objective:** Provide a working prototype that detects potential data poisoning in computer vision training datasets and document the technical approach.
- **Scope assumptions:** Focused on tabular feature matrices derived from 32x32 RGB imagery; no persistent database or distributed processing.
- **Delivered artefacts:** FastAPI backend (`src/api.py`), ensemble detector implementation (`src/detectors.py`), utilities for data preparation and visualisation (`src/utils.py`), test suite (`tests/test_detectors.py`), and this technical overview.
- **Reference material:** The provided background document informed detector selection and evaluation criteria; supplemental notes appear inline in the codebase.

## Highlights
- Ensemble method combining distribution, reconstruction, density, and label-consistency signals.
- FastAPI REST interface with async file ingestion, in-memory scan history, and risk scoring.
- Utilities for loading images, generating synthetic attack datasets, and visualising detection output.
- Reproducible testing suite covering core detectors and poisoning generators.

## Repository Layout
```
.
|-- src/
|   |-- api.py                  # FastAPI service and endpoint logic
|   |-- detectors.py            # DataPoisoningDetector ensemble implementation
|   |-- utils.py                # Loaders, poison generators, visualisations
|   `-- __init__.py
|-- tests/
|   `-- test_detectors.py       # unittest suite for algorithms and utilities
|-- data/                       # Sample and generated datasets (gitignored)
|-- results/                    # JSON scan reports and artefacts
|-- create_test_datasets.py     # Script to build Digits benchmarks
|-- requirements.txt
`-- detector_playground.ipynb                  # Exploratory notebook
```

## Detection Workflow
1. **Ingestion:** `/scan_training_data` accepts `.npz`, `.npy`, or `.zip` uploads. Image archives are resized to 32x32 RGB, flattened, normalised, and returned as feature vectors alongside filenames.
2. **Reference fitting:** A clean reference dataset (provided explicitly or sampled from the first 80 percent of the upload) is scaled with `StandardScaler`. Core statistics (mean, median, std, covariance inverse) and optional label distribution summaries are cached.
3. **Algorithm execution:** The ensemble runs six scorers: Isolation Forest, feature-wise KS distribution shift, feedforward autoencoder reconstruction loss, kNN influence approximation, logistic label consistency, and z-score outlier analysis.
4. **Calibration:** Each signal is normalised against reference quantiles (default 99th percentile) to produce comparable scores. Method-specific and ensemble thresholds are derived from reference tails.
5. **Aggregation:** Weighted scores (default weights sum to 1.0) yield an ensemble distribution. Threat score is computed from the mean and tail elevation of the ensemble relative to the baseline.
6. **Reporting:** Results include per-method scores, flagged indices, threat score, and calibration metadata. Detailed JSON artefacts are persisted under `results/` and can be visualised with `ResultVisualizer` utilities.

## Ensemble Algorithms
- **Isolation Forest:** 200 estimators, contamination prior supplied via API. Produces anomaly scores that are inverted and rescaled against the reference distribution.
- **Distribution Shift:** Feature-wise Kolmogorov-Smirnov statistics weight absolute deviations from the reference median, offering sensitivity to subtle shifts and class-agnostic backdoors.
- **Neural Autoencoder:** Feedforward autoencoder trained on the reference set; reconstruction MSE surfaces samples that fall off the learned manifold.
- **Influence Approximation:** Combines k-nearest-neighbour distances, Mahalanobis shift, class-conditional centroids, and logistic margin penalties to approximate influence functions without full retraining.
- **Label Consistency:** Logistic regression trained on reference data checks whether provided labels align with predicted probabilities and penalises high-entropy assignments.
- **Z-score Outlier Scan:** Tracks the maximum, mean, and high-variance feature frequency to capture extreme per-feature deviations that escape other detectors.

Weights and contamination can be tuned through `DataPoisoningDetector` constructor parameters.

## Implementation Considerations
- Reference statistics and thresholds are cached after `fit`; always call `detector.fit` before invoking detection routines.
- `baseline_quantile` (default 0.99) governs sensitivity. Lower values reduce false negatives but may flag more benign samples.
- Covariance inversion gracefully degrades to Euclidean distances when matrices are singular.
- Logistic calibration is only available when reference labels include at least two classes; otherwise label-based scores fall back to zero.
- All intermediate arrays are cast to `float32` to control memory for large datasets.

## API Usage
Start the server:
```
uvicorn src.api:app --reload
```
Key endpoints:

| Endpoint | Method | Description |
| --- | --- | --- |
| `/health` | GET | Returns service status and whether the detector has been fitted. |
| `/scan_training_data` | POST | Multipart upload for datasets; runs the ensemble and returns risk assessment. |
| `/scan/{scan_id}` | GET | Retrieve previously computed scan JSON from in-memory cache. |
| `/list_scans` | GET | Enumerate completed scans with summary statistics. |
| `/generate_test_poison` | POST | Create synthetic poisoned datasets (label flip, outlier injection, backdoor). |

### Scanning Datasets
- Required form field: `dataset` containing a `.npz`, `.npy`, or `.zip` archive of images.
- Optional field: `reference_dataset` providing clean data; otherwise 80 percent of the uploaded dataset is used for fitting.
- Optional `contamination_threshold` (float between 0 and 1) to inform isolation forest calibration.



Responses include:
- `overall_threat_score` and qualitative `risk_level` (LOW, MEDIUM, HIGH).
- `flagged_sample_indices` (capped at 50) and `num_flagged_samples`.
- Per-method score arrays under `individual_scores` and the fused `ensemble_scores`.
- File persistence path (`results/scan_<scan_id>.json`) via logs.

## Data Utilities and Experimentation
- `ImageDatasetLoader` handles image ingestion, resizing, normalisation, and flattening for inference pipelines.
- `PoisonGenerator` provides attack recipes:
  - `create_label_flip_poison`
  - `create_outlier_injection_poison`
  - `create_backdoor_poison`
- `ResultVisualizer` supplies Matplotlib and seaborn plots plus text-based threat reports for rapid triage.
- `create_test_datasets.py` constructs balanced scikit-learn Digits subsets, applies poisoning, and runs the detector while saving reports under `results/`.
- `detector_playground.ipynb` offers an interactive playground for exploratory analysis.

## Getting Started
1. Create a virtual environment and install dependencies:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Launch the API with uvicorn (see above) or embed `DataPoisoningDetector` directly in notebooks and scripts.
3. Upload datasets through the REST API or interact with the detector programmatically:
   ```python
   from src.detectors import DataPoisoningDetector
   import numpy as np

   detector = DataPoisoningDetector(contamination=0.05)
   detector.fit(X_clean, y_clean)
   results = detector.ensemble_detect(X_eval, y_eval)
   ```
   or use `detector_playground.ipynb` notebook.

## Testing
Run the automated suite:
```
python tests/test_detectors.py
```
Tests cover detector initialisation, per-algorithm behaviour, ensemble aggregation, and poison generation utilities.

## Future Enhancements
- Expand the autoencoder architecture (deeper or convolutional variants) for higher fidelity reconstructions when GPU resources are available.
- Add benchmarking scripts to quantify detector precision/recall against curated poison corpora.

