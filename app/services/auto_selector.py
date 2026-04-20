import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import dendrogram, linkage
from typing import Tuple, Dict, Any, List

class AutoAlgorithmSelector:
    """Intelligent algorithm selector based on data properties"""
    
    @staticmethod
    def compute_dataset_properties(X: np.ndarray) -> Dict[str, Any]:
        """Compute properties to determine best algorithm"""
        properties = {
            "n_samples": X.shape[0],
            "n_features": X.shape[1],
            "dimensionality_ratio": X.shape[0] / max(X.shape[1], 1),
        }
        
        # Compute variance per feature
        properties["avg_variance"] = float(np.var(X, axis=0).mean())
        properties["max_variance"] = float(np.var(X, axis=0).max())
        
        # Compute density distribution
        distances = pdist(X, metric='euclidean')
        properties["avg_distance"] = float(np.mean(distances))
        properties["std_distance"] = float(np.std(distances))
        
        # Compute sparsity
        properties["sparsity"] = float(np.sum(distances > np.percentile(distances, 75)) / len(distances))
        
        # Cluster separability
        properties["min_distance"] = float(np.min(distances))
        properties["max_distance"] = float(np.max(distances))
        
        return properties
    
    @staticmethod
    def select_algorithm(properties: Dict[str, Any]) -> Tuple[str, str, float]:
        """Select best algorithm based on properties"""
        
        avg_var = properties.get("avg_variance", 0)
        sparsity = properties.get("sparsity", 0)
        dimensionality_ratio = properties.get("dimensionality_ratio", 0)
        std_distance = properties.get("std_distance", 0)
        
        # Decision logic
        reasons = []
        scores = {"kmeans": 0, "dbscan": 0, "spectral": 0}
        
        # High variance → favor spectral
        if avg_var > 1.0:
            scores["spectral"] += 2
            reasons.append("High feature variance detected")
        
        # High sparsity → favor DBSCAN
        if sparsity > 0.5:
            scores["dbscan"] += 2
            reasons.append("Non-uniform density distribution")
        
        # Low dimensionality ratio → favor DBSCAN
        if dimensionality_ratio < 100:
            scores["dbscan"] += 1
            reasons.append("High-dimensional space")
        
        # High std in distances → non-linear clusters
        if std_distance > np.mean([properties.get("std_distance", 0)]):
            scores["spectral"] += 1
            reasons.append("Non-linear cluster boundaries detected")
        
        # Default bias toward K-Means (most robust)
        scores["kmeans"] += 1
        
        # Select algorithm with highest score
        selected = max(scores, key=scores.get)
        confidence = scores[selected] / sum(scores.values())
        
        reason_text = " + ".join(reasons) if reasons else "Balanced dataset properties"
        
        return selected, reason_text, confidence
    
    @staticmethod
    def auto_detect_n_clusters(X: np.ndarray, max_k: int = 10) -> Tuple[int, float]:
        """Auto-detect optimal number of clusters using elbow method"""
        from sklearn.cluster import KMeans
        
        inertias = []
        K_range = range(2, min(max_k + 1, X.shape[0]))
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=5)
            kmeans.fit(X)
            inertias.append(kmeans.inertia_)
        
        # Detect elbow using second derivative
        inertias = np.array(inertias)
        second_diff = np.diff(inertias, 2)
        
        if len(second_diff) > 0:
            elbow_idx = np.argmax(second_diff) + 2  # +2 because of double diff
            optimal_k = list(K_range)[elbow_idx]
        else:
            optimal_k = 3
        
        # Confidence based on elbow sharpness
        confidence = float(min(1.0, np.abs(second_diff[elbow_idx - 2]) / (np.mean(np.abs(second_diff)) + 1e-6)))
        
        return optimal_k, confidence
