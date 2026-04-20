from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import numpy as np

class DataPoint(BaseModel):
    features: List[float]
    label: Optional[int] = None

class ClusteringRequest(BaseModel):
    data: List[List[float]]
    algorithm: Optional[str] = "auto"
    n_clusters: Optional[int] = None
    eps: Optional[float] = 0.5
    min_samples: Optional[int] = 5

class MetricsResponse(BaseModel):
    silhouette_score: float
    davies_bouldin_index: float
    calinski_harabasz_index: float
    inertia: float
    interpretation: Dict[str, str]

class ClusteringResponse(BaseModel):
    labels: List[int]
    centroids: Optional[List[List[float]]]
    metrics: MetricsResponse
    algorithm_used: str
    n_clusters: int
    confidence_score: float
    explanation: Dict[str, Any]

class AlgoSelectionResponse(BaseModel):
    selected_algorithm: str
    reason: str
    confidence: float
    dataset_properties: Dict[str, Any]

class ImageSegmentationRequest(BaseModel):
    image_data: str  # base64 encoded
    n_clusters: int
    algorithm: str = "kmeans"

class ReportRequest(BaseModel):
    clustering_result: Dict[str, Any]
    dataset_summary: Dict[str, Any]
    include_graphs: bool = True
