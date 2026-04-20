import numpy as np
from typing import Dict, List, Any

class ClusterExplainer:
    """Explainable AI for clustering decisions"""
    
    @staticmethod
    def explain_point_assignment(point: np.ndarray, centroid: np.ndarray, 
                                 all_centroids: np.ndarray, label: int) -> Dict[str, Any]:
        """Explain why a point belongs to a cluster"""
        
        distances = np.linalg.norm(all_centroids - point, axis=1)
        sorted_indices = np.argsort(distances)
        
        explanation = {
            "assigned_cluster": int(label),
            "distance_to_centroid": float(distances[label]),
            "distance_to_nearest": float(distances[sorted_indices[0]]),
            "distance_to_second": float(distances[sorted_indices[1]]) if len(sorted_indices) > 1 else float('inf'),
            "margin": float(distances[sorted_indices[1]] - distances[sorted_indices[0]]) if len(sorted_indices) > 1 else 0,
            "reasoning": f"Point is closest to cluster {label} with margin of {distances[sorted_indices[1]] - distances[sorted_indices[0]]:.3f} units"
        }
        
        return explanation
    
    @staticmethod
    def identify_boundary_points(X: np.ndarray, labels: np.ndarray, 
                                 centroids: np.ndarray, 
                                 percentile: float = 75) -> Dict[str, List[int]]:
        """Identify boundary points (edge points) between clusters"""
        
        boundary_info = {"boundary_points": [], "core_points": [], "noise_points": []}
        
        for i, (point, label) in enumerate(zip(X, labels)):
            if label == -1:
                boundary_info["noise_points"].append(i)
            else:
                # Compute distance to own centroid
                dist_to_own = np.linalg.norm(point - centroids[label])
                
                # Compute distances to all centroids
                all_dists = np.linalg.norm(centroids - point, axis=1)
                second_closest = np.partition(all_dists, 1)[1]
                
                # If close to second centroid, mark as boundary
                if second_closest / (dist_to_own + 1e-6) < 1.5:
                    boundary_info["boundary_points"].append(i)
                else:
                    boundary_info["core_points"].append(i)
        
        return boundary_info
    
    @staticmethod
    def explain_algorithm_choice(algorithm: str, dataset_props: Dict[str, Any]) -> str:
        """Explain why specific algorithm was chosen"""
        
        explanations = {
            "kmeans": "K-Means selected for spherical, well-separated clusters with clear boundaries.",
            "dbscan": "DBSCAN selected for density-based clustering, handling noise and arbitrary shapes.",
            "spectral": "Spectral clustering selected for non-linear clusters and complex geometries."
        }
        
        return explanations.get(algorithm, "Algorithm selected based on dataset properties.")
    
    @staticmethod
    def generate_cluster_summary(X: np.ndarray, labels: np.ndarray, 
                                centroids: np.ndarray) -> List[Dict[str, Any]]:
        """Generate summary for each cluster"""
        
        summaries = []
        
        for cluster_id in np.unique(labels):
            if cluster_id == -1:
                continue
            
            cluster_points = X[labels == cluster_id]
            
            summary = {
                "cluster_id": int(cluster_id),
                "n_points": len(cluster_points),
                "centroid": centroids[cluster_id].tolist() if cluster_id < len(centroids) else None,
                "radius": float(np.mean([np.linalg.norm(p - centroids[cluster_id]) for p in cluster_points])),
                "density": float(len(cluster_points) / (np.pi * (np.mean([np.linalg.norm(p - centroids[cluster_id]) for p in cluster_points]) ** 2) + 1e-6)),
            }
            
            summaries.append(summary)
        
        return summaries
