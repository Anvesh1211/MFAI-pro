import numpy as np
from sklearn.cluster import KMeans, DBSCAN, SpectralClustering
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, Any, List, Optional

class ClusteringService:
    """Main clustering service with multiple algorithms"""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.scaler = StandardScaler()
    
    def prepare_data(self, data: List[List[float]]) -> np.ndarray:
        """Prepare and normalize data"""
        X = np.array(data)
        X = self.scaler.fit_transform(X)
        return X
    
    def kmeans_clustering(self, X: np.ndarray, n_clusters: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """K-Means clustering"""
        kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
        labels = kmeans.fit_predict(X)
        return labels, kmeans.cluster_centers_
    
    def dbscan_clustering(self, X: np.ndarray, eps: float = 0.5, min_samples: int = 5) -> np.ndarray:
        """DBSCAN clustering"""
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels = dbscan.fit_predict(X)
        return labels
    
    def spectral_clustering(self, X: np.ndarray, n_clusters: int = 3) -> np.ndarray:
        """Spectral clustering"""
        spectral = SpectralClustering(
            n_clusters=n_clusters, 
            affinity='nearest_neighbors',
            random_state=self.random_state
        )
        labels = spectral.fit_predict(X)
        return labels
    
    def get_centroids(self, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Compute cluster centroids"""
        centroids = []
        for i in np.unique(labels):
            if i >= 0:  # Skip noise points (-1)
                centroids.append(X[labels == i].mean(axis=0))
        return np.array(centroids) if centroids else None
