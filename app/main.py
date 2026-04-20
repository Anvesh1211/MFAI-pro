import json
import numpy as np
import traceback
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
import pandas as pd
from typing import List, Dict, Any
import os

from app.config import ALLOWED_ORIGINS, UPLOAD_DIR
from app.models.schema import (
    ClusteringRequest, ClusteringResponse, MetricsResponse,
    AlgoSelectionResponse, ImageSegmentationRequest
)
from app.services.clustering_service import ClusteringService
from app.services.auto_selector import AutoAlgorithmSelector
from app.services.metrics_service import MetricsService
from app.explainability.cluster_reasoning import ClusterExplainer
from app.services.segmentation_service import ImageSegmentationService

# Create upload directory
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize FastAPI
app = FastAPI(
    title="Spectral Clustering Explorer Pro",
    description="AI-Powered Clustering Analysis Platform",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
clustering_service = ClusteringService()
metrics_service = MetricsService()
explainer = ClusterExplainer()

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, set):
            return list(obj)
        return super().default(obj)

@app.get("/")
async def root():
    return {
        "message": "Spectral Clustering Explorer Pro API",
        "version": "1.0.0",
        "status": "running"
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.post("/auto-select")
async def auto_select_algorithm(request: ClusteringRequest):
    """Auto-select best clustering algorithm based on data properties"""
    try:
        X = clustering_service.prepare_data(request.data)
        
        # Compute properties
        properties = AutoAlgorithmSelector.compute_dataset_properties(X)
        
        # Select algorithm
        selected_algo, reason, confidence = AutoAlgorithmSelector.select_algorithm(properties)
        
        # Auto-detect optimal K if not provided
        optimal_k, k_confidence = AutoAlgorithmSelector.auto_detect_n_clusters(X, max_k=10)
        
        return {
            "selected_algorithm": selected_algo,
            "reason": reason,
            "confidence": float(confidence),
            "optimal_k": optimal_k,
            "k_confidence": float(k_confidence),
            "dataset_properties": {k: float(v) if isinstance(v, (int, float, np.number)) else v 
                                  for k, v in properties.items()}
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/cluster")
async def cluster_data(request: ClusteringRequest):
    """Perform clustering on data"""
    try:
        X = clustering_service.prepare_data(request.data)
        
        # Determine algorithm
        if request.algorithm == "auto":
            _, algo_selected, _ = AutoAlgorithmSelector.select_algorithm(
                AutoAlgorithmSelector.compute_dataset_properties(X)
            )
        else:
            algo_selected = request.algorithm
        
        # Perform clustering
        if algo_selected == "kmeans":
            n_clusters = request.n_clusters or 3
            labels, centroids = clustering_service.kmeans_clustering(X, n_clusters)
        elif algo_selected == "dbscan":
            labels = clustering_service.dbscan_clustering(X, request.eps, request.min_samples)
            centroids = clustering_service.get_centroids(X, labels)
        elif algo_selected == "spectral":
            n_clusters = request.n_clusters or 3
            labels = clustering_service.spectral_clustering(X, n_clusters)
            centroids = clustering_service.get_centroids(X, labels)
        else:
            n_clusters = request.n_clusters or 3
            labels, centroids = clustering_service.kmeans_clustering(X, n_clusters)
        
        # Compute metrics
        metrics_dict = metrics_service.compute_metrics(X, labels)
        interpretations = metrics_service.interpret_metrics(metrics_dict)
        
        metrics_response = MetricsResponse(
            silhouette_score=metrics_dict.get("silhouette_score", 0),
            davies_bouldin_index=metrics_dict.get("davies_bouldin_index", float('inf')),
            calinski_harabasz_index=metrics_dict.get("calinski_harabasz_index", 0),
            inertia=metrics_dict.get("inertia", float('inf')),
            interpretation=interpretations
        )
        
        # Generate explanations
        explanation = {
            "algorithm_choice": ClusterExplainer.explain_algorithm_choice(algo_selected, {}),
            "cluster_summaries": ClusterExplainer.generate_cluster_summary(X, labels, centroids),
            "boundary_info": ClusterExplainer.identify_boundary_points(X, labels, centroids),
            "n_noise_points": int(metrics_dict.get("n_noise_points", 0))
        }
        
        return ClusteringResponse(
            labels=labels.tolist(),
            centroids=centroids.tolist() if centroids is not None else None,
            metrics=metrics_response,
            algorithm_used=algo_selected,
            n_clusters=int(metrics_dict.get("n_clusters", 0)),
            confidence_score=0.85,
            explanation=explanation
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/segment-image")
async def segment_image(file: UploadFile = File(...), n_clusters: int = 5, algorithm: str = "color"):
    """Segment image by color or spatial clustering"""
    try:
        # Validate file type
        if not file.content_type or not file.content_type.startswith("image/"):
            raise ValueError(f"Invalid file type: {file.content_type}. Expected image file.")
        
        # Read file
        image_data = await file.read()
        if not image_data:
            raise ValueError("Uploaded file is empty")
        
        from io import BytesIO
        from PIL import Image
        
        # Open image
        image = Image.open(BytesIO(image_data))
        
        # Validate image dimensions
        if image.width < 10 or image.height < 10:
            raise ValueError("Image too small. Minimum 10x10 pixels required.")
        
        # Perform segmentation
        if algorithm == "color":
            segmented, labels = ImageSegmentationService.segment_by_color(image, n_clusters)
        elif algorithm == "spatial":
            segmented, labels = ImageSegmentationService.segment_with_spatial(image, n_clusters)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        
        # Encode images
        original_b64 = ImageSegmentationService.encode_image(image)
        segmented_b64 = ImageSegmentationService.encode_image(segmented)
        
        return {
            "success": True,
            "original": original_b64,
            "segmented": segmented_b64,
            "n_clusters": n_clusters,
            "algorithm": algorithm,
            "shape": image.size,
            "message": "Image segmented successfully"
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image processing error: {str(e)}")

@app.post("/upload")
async def upload_data(file: UploadFile = File(...)):
    """Upload CSV or data file"""
    try:
        # Validate file
        if not file.filename:
            raise ValueError("No filename provided")
        
        # Check file extension
        if not file.filename.lower().endswith('.csv'):
            raise ValueError(f"Invalid file type. Expected .csv file, got: {file.filename}")
        
        # Read file content
        contents = await file.read()
        if not contents:
            raise ValueError("Uploaded file is empty")
        
        # Parse CSV
        import io
        df = pd.read_csv(io.BytesIO(contents))
        
        if len(df) == 0:
            raise ValueError("CSV file is empty (no rows)")
        
        # Extract numeric data
        numeric_df = df.select_dtypes(include=[np.number])
        
        if len(numeric_df.columns) == 0:
            raise ValueError("No numeric columns found in CSV file")
        
        return {
            "success": True,
            "n_rows": len(df),
            "n_columns": len(numeric_df.columns),
            "columns": numeric_df.columns.tolist(),
            "data": numeric_df.values.tolist(),
            "summary": numeric_df.describe().to_dict(),
            "message": f"Loaded {len(df)} rows with {len(numeric_df.columns)} numeric columns"
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except pd.errors.ParserError as e:
        raise HTTPException(status_code=400, detail=f"CSV parsing error: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

@app.post("/compare")
async def compare_algorithms(request: ClusteringRequest):
    """Compare all three clustering algorithms"""
    try:
        X = clustering_service.prepare_data(request.data)
        n_clusters = request.n_clusters or 3
        
        results = {}
        
        # K-Means
        try:
            labels_km, centroids_km = clustering_service.kmeans_clustering(X, n_clusters)
            metrics_km = metrics_service.compute_metrics(X, labels_km)
            results["kmeans"] = {
                "silhouette": metrics_km.get("silhouette_score", 0),
                "db_index": metrics_km.get("davies_bouldin_index", float('inf')),
                "ch_index": metrics_km.get("calinski_harabasz_index", 0),
                "time": "~10ms"
            }
        except:
            results["kmeans"] = {"error": "Failed"}
        
        # DBSCAN
        try:
            labels_db = clustering_service.dbscan_clustering(X, 0.5, 5)
            metrics_db = metrics_service.compute_metrics(X, labels_db)
            results["dbscan"] = {
                "silhouette": metrics_db.get("silhouette_score", 0),
                "db_index": metrics_db.get("davies_bouldin_index", float('inf')),
                "ch_index": metrics_db.get("calinski_harabasz_index", 0),
                "time": "~5ms"
            }
        except:
            results["dbscan"] = {"error": "Failed"}
        
        # Spectral
        try:
            labels_sp = clustering_service.spectral_clustering(X, n_clusters)
            metrics_sp = metrics_service.compute_metrics(X, labels_sp)
            results["spectral"] = {
                "silhouette": metrics_sp.get("silhouette_score", 0),
                "db_index": metrics_sp.get("davies_bouldin_index", float('inf')),
                "ch_index": metrics_sp.get("calinski_harabasz_index", 0),
                "time": "~50ms"
            }
        except:
            results["spectral"] = {"error": "Failed"}
        
        return {"comparison": results}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/datasets")
async def get_sample_datasets():
    """Get available sample datasets"""
    return {
        "datasets": [
            {"name": "iris", "description": "Iris flower dataset", "n_samples": 150, "n_features": 4},
            {"name": "blobs", "description": "Synthetic blob clusters", "n_samples": 300, "n_features": 2},
            {"name": "moons", "description": "Two interleaving half circles", "n_samples": 300, "n_features": 2},
            {"name": "circles", "description": "Concentric circles", "n_samples": 300, "n_features": 2},
            {"name": "aniso", "description": "Anisotropic Gaussian blobs", "n_samples": 300, "n_features": 2},
        ]
    }

@app.post("/load-dataset/{dataset_name}")
async def load_dataset(dataset_name: str):
    """Load sample dataset"""
    try:
        from sklearn import datasets
        
        if dataset_name == "iris":
            data = datasets.load_iris()
            X = data.data
            y = data.target
        elif dataset_name == "blobs":
            X, y = datasets.make_blobs(n_samples=300, centers=4, n_features=2, random_state=42)
        elif dataset_name == "moons":
            X, y = datasets.make_moons(n_samples=300, noise=0.1)
        elif dataset_name == "circles":
            X, y = datasets.make_circles(n_samples=300, noise=0.1, factor=0.3)
        elif dataset_name == "aniso":
            X, y = datasets.make_blobs(n_samples=300, cluster_std=[1.0, 2.5, 0.5], random_state=42)
        else:
            raise HTTPException(status_code=404, detail="Dataset not found")
        
        return {
            "data": X.tolist(),
            "labels": y.tolist() if y is not None else None,
            "name": dataset_name,
            "shape": X.shape
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Alias endpoints for clearer API
@app.post("/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    """Upload and parse CSV file - alias for /upload"""
    return await upload_data(file)

@app.post("/upload-image")
async def upload_image(file: UploadFile = File(...)):
    """Upload and validate image file"""
    try:
        # Validate file type
        if not file.content_type or not file.content_type.startswith("image/"):
            raise ValueError(f"Invalid file type: {file.content_type}. Expected image file.")
        
        # Read file
        image_data = await file.read()
        if not image_data:
            raise ValueError("Uploaded file is empty")
        
        from io import BytesIO
        from PIL import Image
        
        # Open image to validate
        image = Image.open(BytesIO(image_data))
        
        return {
            "success": True,
            "filename": file.filename,
            "size": image.size,
            "format": image.format,
            "mode": image.mode,
            "message": "Image uploaded successfully"
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image validation error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
