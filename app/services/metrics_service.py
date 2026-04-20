import numpy as np
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score, 
    calinski_harabasz_score
)
from typing import Dict, Tuple, Any

class MetricsService:
    """Clustering evaluation and interpretation"""
    
    @staticmethod
    def compute_metrics(X: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """Compute all clustering metrics"""
        
        # Filter out noise points (-1)
        valid_mask = labels >= 0
        X_valid = X[valid_mask]
        labels_valid = labels[valid_mask]
        
        metrics = {}
        
        # Silhouette Score
        if len(np.unique(labels_valid)) > 1 and len(labels_valid) > 0:
            metrics["silhouette_score"] = float(silhouette_score(X_valid, labels_valid))
        else:
            metrics["silhouette_score"] = 0.0
        
        # Davies-Bouldin Index (lower is better)
        if len(np.unique(labels_valid)) > 1:
            metrics["davies_bouldin_index"] = float(davies_bouldin_score(X_valid, labels_valid))
        else:
            metrics["davies_bouldin_index"] = float('inf')
        
        # Calinski-Harabasz Score (higher is better)
        if len(np.unique(labels_valid)) > 1:
            metrics["calinski_harabasz_index"] = float(calinski_harabasz_score(X_valid, labels_valid))
        else:
            metrics["calinski_harabasz_index"] = 0.0
        
        # Inertia (for KMeans)
        from sklearn.cluster import KMeans
        if len(np.unique(labels_valid)) > 1:
            kmeans = KMeans(n_clusters=len(np.unique(labels_valid)), n_init=5)
            kmeans.fit(X_valid)
            metrics["inertia"] = float(kmeans.inertia_)
        else:
            metrics["inertia"] = float('inf')
        
        # Count noise points
        metrics["n_noise_points"] = int(np.sum(labels == -1))
        metrics["n_clusters"] = int(len(np.unique(labels_valid)))
        
        return metrics
    
    @staticmethod
    def interpret_metrics(metrics: Dict[str, Any]) -> Dict[str, str]:
        """Generate human-readable interpretations"""
        
        interpretations = {}
        
        # Silhouette Score interpretation
        sil = metrics.get("silhouette_score", 0)
        if sil > 0.7:
            interpretations["silhouette"] = f"✓ Strong clustering ({sil:.3f})"
        elif sil > 0.5:
            interpretations["silhouette"] = f"⚠ Reasonable clustering ({sil:.3f})"
        elif sil > 0.25:
            interpretations["silhouette"] = f"✗ Weak clustering ({sil:.3f})"
        else:
            interpretations["silhouette"] = f"✗ Poor clustering ({sil:.3f})"
        
        # Davies-Bouldin Index interpretation
        db = metrics.get("davies_bouldin_index", float('inf'))
        if db < 0.5:
            interpretations["davies_bouldin"] = f"✓ Well-separated clusters ({db:.3f})"
        elif db < 1.0:
            interpretations["davies_bouldin"] = f"⚠ Moderate separation ({db:.3f})"
        else:
            interpretations["davies_bouldin"] = f"✗ Overlapping clusters ({db:.3f})"
        
        # Calinski-Harabasz Index interpretation
        ch = metrics.get("calinski_harabasz_index", 0)
        if ch > 100:
            interpretations["calinski_harabasz"] = f"✓ Excellent separation ({ch:.1f})"
        elif ch > 50:
            interpretations["calinski_harabasz"] = f"⚠ Good separation ({ch:.1f})"
        else:
            interpretations["calinski_harabasz"] = f"✗ Poor separation ({ch:.1f})"
        
        # Noise points
        noise = metrics.get("n_noise_points", 0)
        if noise > 0:
            interpretations["noise"] = f"⚠ {noise} noise points detected"
        else:
            interpretations["noise"] = "✓ No noise points"
        
        return interpretations
