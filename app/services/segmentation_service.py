import numpy as np
from PIL import Image
import base64
import io
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, Any

class ImageSegmentationService:
    """Image color and texture clustering"""
    
    @staticmethod
    def decode_image(image_data: str) -> Image.Image:
        """Decode base64 image"""
        image_bytes = base64.b64decode(image_data.split(',')[1] if ',' in image_data else image_data)
        image = Image.open(io.BytesIO(image_bytes))
        return image
    
    @staticmethod
    def encode_image(image: Image.Image) -> str:
        """Encode image to base64"""
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        image_data = base64.b64encode(buffer.getvalue()).decode()
        return f"data:image/png;base64,{image_data}"
    
    @staticmethod
    def segment_by_color(image: Image.Image, n_clusters: int) -> Tuple[Image.Image, np.ndarray]:
        """Segment image by color clustering"""
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Get pixel data
        image_array = np.array(image)
        height, width, _ = image_array.shape
        
        # Reshape to (n_pixels, 3)
        pixels = image_array.reshape(-1, 3)
        pixels = pixels.astype(float) / 255.0
        
        # Cluster colors
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=5)
        labels = kmeans.fit_predict(pixels)
        
        # Map to cluster centers
        centers = kmeans.cluster_centers_
        segmented_pixels = centers[labels]
        segmented_pixels = (segmented_pixels * 255).astype(np.uint8)
        
        # Reshape back
        segmented_image = segmented_pixels.reshape(height, width, 3)
        segmented_image = Image.fromarray(segmented_image)
        
        return segmented_image, labels.reshape(height, width)
    
    @staticmethod
    def segment_with_spatial(image: Image.Image, n_clusters: int, 
                            spatial_weight: float = 0.1) -> Tuple[Image.Image, np.ndarray]:
        """Segment image considering both color and spatial location"""
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        image_array = np.array(image)
        height, width, _ = image_array.shape
        
        # Get pixel coordinates and colors
        y_coords, x_coords = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
        pixels = image_array.reshape(-1, 3).astype(float) / 255.0
        spatial = np.column_stack([y_coords.flatten() / height, x_coords.flatten() / width])
        
        # Combine features
        features = np.column_stack([pixels, spatial * spatial_weight])
        
        # Normalize
        scaler = StandardScaler()
        features = scaler.fit_transform(features)
        
        # Cluster
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=5)
        labels = kmeans.fit_predict(features)
        
        # Map back to colors (use original color centers)
        centers = kmeans.cluster_centers_[:, :3]
        centers = np.clip(centers, 0, 1)
        
        segmented_pixels = centers[labels]
        segmented_pixels = (segmented_pixels * 255).astype(np.uint8)
        segmented_image = segmented_pixels.reshape(height, width, 3)
        
        return Image.fromarray(segmented_image), labels.reshape(height, width)
