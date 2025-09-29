"""
FastAPI server for Data Poisoning Detection
Exposes /scan_training_data endpoint as specified in CipherGenix plan
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List, Dict
import numpy as np
import json
import io
import zipfile
import tempfile
import os
from datetime import datetime
import logging
import traceback

# Import our detection modules
from detectors import DataPoisoningDetector
from utils import ImageDatasetLoader, PoisonGenerator, save_results

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="CipherGenix Data Poisoning Detection API",
    description="Prototype system for detecting potential data poisoning in computer vision training datasets",
    version="1.0.0"
)

# Global detector instance (in production, this would be managed differently)
detector = DataPoisoningDetector()
image_loader = ImageDatasetLoader()

# Request/Response models
class ScanResponse(BaseModel):
    """Response model for scan results"""
    scan_id: str
    timestamp: str
    overall_threat_score: float
    risk_level: str
    dataset_size: int
    num_flagged_samples: int
    flagged_rate: float
    flagged_sample_indices: List[int]
    individual_scores: Dict[str, List[float]]
    ensemble_scores: List[float]
    recommendation: str

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    timestamp: str
    detector_ready: bool

# In-memory storage for scan results (in production, use proper database)
scan_results = {}


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        detector_ready=detector.is_fitted
    )


@app.post("/scan_training_data", response_model=ScanResponse)
async def scan_training_data(
    dataset: UploadFile = File(...),
    reference_dataset: Optional[UploadFile] = File(None),
    contamination_threshold: float = 0.1
):
    """
    Main endpoint for scanning training datasets for poisoning
    
    Args:
        dataset: ZIP file containing images or numpy array file
        reference_dataset: Optional clean reference dataset for comparison
        contamination_threshold: Expected contamination rate (0.0-1.0)
    
    Returns:
        ScanResponse: Comprehensive detection results
    """
    
    scan_id = f"scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    logger.info(f"Starting scan {scan_id}")
    
    try:
        # Load and preprocess dataset
        X, y, filenames = await _load_dataset_from_upload(dataset)
        
        if len(X) == 0:
            raise HTTPException(status_code=400, detail="No valid data found in uploaded dataset")
        
        logger.info(f"Loaded dataset with {len(X)} samples, {X.shape[1]} features")
        
        # Handle reference dataset if provided
        if reference_dataset:
            logger.info("Loading reference dataset...")
            X_ref, y_ref, _ = await _load_dataset_from_upload(reference_dataset)
            if len(X_ref) > 0:
                # Fit detector on reference data
                detector.contamination = contamination_threshold
                detector.fit(X_ref, y_ref)
            else:
                logger.warning("Reference dataset is empty, using subset of main dataset")
                # Use first 80% as reference
                split_idx = int(0.8 * len(X))
                detector.fit(X[:split_idx], y[:split_idx] if y is not None else None)
        else:
            # No reference dataset - use subset of uploaded data as reference
            logger.info("No reference dataset provided, using data subset as reference")
            split_idx = int(0.8 * len(X))
            detector.fit(X[:split_idx], y[:split_idx] if y is not None else None)
        
        # Run detection
        logger.info("Running poisoning detection...")
        results = detector.ensemble_detect(X, y)
        
        # Generate risk assessment
        threat_score = results['overall_threat_score']
        risk_level, recommendation = _assess_risk(threat_score)
        
        # Create response
        scan_response = ScanResponse(
            scan_id=scan_id,
            timestamp=datetime.now().isoformat(),
            overall_threat_score=threat_score,
            risk_level=risk_level,
            dataset_size=results['dataset_size'],
            num_flagged_samples=results['num_flagged_samples'],
            flagged_rate=results['num_flagged_samples'] / results['dataset_size'],
            flagged_sample_indices=results['flagged_sample_indices'][:50],  # Limit to top 50
            individual_scores=results['individual_scores'],
            ensemble_scores=results['ensemble_scores'],
            recommendation=recommendation
        )
        
        # Store results for future reference
        scan_results[scan_id] = results
        
        # Save detailed results to file
        save_path = f"results/scan_{scan_id}.json"
        os.makedirs("results", exist_ok=True)
        save_results(results, save_path)
        
        logger.info(f"✅ Scan {scan_id} completed. Threat score: {threat_score:.3f}")
        return scan_response
        
    except Exception as e:
        logger.error(f"Error in scan {scan_id}: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/scan/{scan_id}")
async def get_scan_results(scan_id: str):
    """Retrieve results from a previous scan"""
    
    if scan_id not in scan_results:
        raise HTTPException(status_code=404, detail=f"Scan {scan_id} not found")
    
    return JSONResponse(content=scan_results[scan_id])


@app.post("/generate_test_poison")
async def generate_test_poison(
    poison_type: str = "label_flip",
    poison_rate: float = 0.1,
    dataset_size: int = 1000
):
    """
    Generate synthetic poisoned dataset for testing
    
    Args:
        poison_type: Type of poison ('label_flip', 'outlier_injection', 'backdoor')
        poison_rate: Fraction of samples to poison (0.0-1.0)
        dataset_size: Total number of samples to generate
    """
    
    try:
        logger.info(f"Generating test poison: {poison_type}, rate={poison_rate}")
        
        # Generate clean synthetic data (simulating image features)
        np.random.seed(42)  # For reproducibility
        X_clean = np.random.randn(dataset_size, 1024)  # 32x32 RGB = 3072, use 1024 for speed
        y_clean = np.random.randint(0, 10, dataset_size)  # 10 classes like CIFAR-10
        
        # Apply poisoning
        if poison_type == "label_flip":
            X_poison, y_poison = PoisonGenerator.create_label_flip_poison(X_clean, y_clean, poison_rate)
        elif poison_type == "outlier_injection":
            X_poison, y_poison = PoisonGenerator.create_outlier_injection_poison(X_clean, y_clean, poison_rate)
        elif poison_type == "backdoor":
            X_poison, y_poison = PoisonGenerator.create_backdoor_poison(X_clean, y_clean, 0, poison_rate)
        else:
            raise HTTPException(status_code=400, detail=f"Unknown poison type: {poison_type}")
        
        # Save datasets
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        clean_path = f"data/clean_samples/synthetic_clean_{timestamp}.npz"
        poison_path = f"data/poisoned_samples/synthetic_{poison_type}_{timestamp}.npz"
        
        os.makedirs("data/clean_samples", exist_ok=True)
        os.makedirs("data/poisoned_samples", exist_ok=True)
        
        np.savez(clean_path, X=X_clean, y=y_clean)
        np.savez(poison_path, X=X_poison, y=y_poison)
        
        return {
            "message": f"Generated {poison_type} poison dataset",
            "clean_dataset_path": clean_path,
            "poisoned_dataset_path": poison_path,
            "poison_rate": poison_rate,
            "dataset_size": len(X_poison)
        }
        
    except Exception as e:
        logger.error(f"Error generating test poison: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/list_scans")
async def list_scans():
    """List all previous scans"""
    
    scan_summaries = []
    for scan_id, results in scan_results.items():
        summary = {
            "scan_id": scan_id,
            "threat_score": results["overall_threat_score"],
            "dataset_size": results["dataset_size"],
            "flagged_samples": results["num_flagged_samples"]
        }
        scan_summaries.append(summary)
    
    return {"scans": scan_summaries, "total_scans": len(scan_summaries)}


# Helper functions
async def _load_dataset_from_upload(upload_file: UploadFile) -> tuple:
    """
    Load dataset from uploaded file (supports ZIP archives and numpy files)
    
    Returns:
        X: Feature matrix
        y: Labels (if available)
        filenames: List of filenames
    """
    
    file_content = await upload_file.read()
    
    try:
        # Try to load as numpy file first
        if upload_file.filename.endswith(('.npz', '.npy')):
            return _load_numpy_file(file_content)
        
        # Try to load as ZIP archive of images
        elif upload_file.filename.endswith('.zip'):
            return _load_zip_images(file_content)
        
        else:
            raise ValueError(f"Unsupported file format: {upload_file.filename}")
            
    except Exception as e:
        logger.error(f"Failed to load dataset from {upload_file.filename}: {e}")
        return np.array([]), None, []


def _load_numpy_file(file_content: bytes) -> tuple:
    """Load dataset from numpy file"""
    
    file_obj = io.BytesIO(file_content)
    
    if file_content.startswith(b'PK'):  # NPZ file
        data = np.load(file_obj)
        X = data['X'] if 'X' in data.files else data['arr_0']
        y = data['y'] if 'y' in data.files else None
        filenames = [f"sample_{i}" for i in range(len(X))]
    else:  # NPY file
        X = np.load(file_obj)
        y = None
        filenames = [f"sample_{i}" for i in range(len(X))]
    
    return X, y, filenames


def _load_zip_images(file_content: bytes) -> tuple:
    """Load images from ZIP archive"""
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Extract ZIP file
        with zipfile.ZipFile(io.BytesIO(file_content), 'r') as zip_ref:
            zip_ref.extractall(temp_dir)
        
        # Load images using ImageDatasetLoader
        X, filenames = image_loader.load_images_from_directory(temp_dir)
        
        # No labels available from images alone
        y = None
        
        return X, y, filenames


def _assess_risk(threat_score: float) -> tuple:
    """
    Assess risk level and provide recommendation based on threat score
    
    Returns:
        risk_level: str
        recommendation: str
    """
    
    if threat_score < 0.3:
        risk_level = "LOW"
        recommendation = "Dataset appears clean. Safe to proceed with training."
    elif threat_score < 0.6:
        risk_level = "MEDIUM"
        recommendation = "Some suspicious samples detected. Review flagged samples and consider cleaning dataset before training."
    else:
        risk_level = "HIGH" 
        recommendation = "Significant poisoning detected. DO NOT use for training without thorough investigation and dataset cleaning."
    
    return risk_level, recommendation


# Run the server
if __name__ == "__main__":
    import uvicorn
    
    logger.info("Starting CipherGenix Data Poisoning Detection API...")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")