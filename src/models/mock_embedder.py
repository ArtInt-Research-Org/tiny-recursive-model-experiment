"""
Mock embedder for testing the TRM pipeline without loading actual models.
Uses synthetic embeddings based on image content.
"""

from typing import List
from PIL import Image
import mlx.core as mx
import numpy as np


class MockEmbedder:
    """
    Mock embedder that generates deterministic embeddings for testing.
    Embeddings are based on image hash so same images get same embeddings.
    """

    def __init__(self, embedding_dim: int = 2048):
        """
        Initialize mock embedder.

        Args:
            embedding_dim: Dimension of embeddings to generate
        """
        self.embedding_dim = embedding_dim

    def encode_images(self, images: List[Image.Image]) -> mx.array:
        """
        Generate synthetic embeddings for images.

        Args:
            images: List of PIL Images

        Returns:
            MLX array of shape [batch_size, embedding_dim]
        """
        if not images:
            raise ValueError("Empty image list")

        embeddings = []
        for img in images:
            # Convert image to array for hashing
            img_array = np.array(img)
            # Create seed from image hash
            seed = hash(img_array.tobytes()) % (2**32)

            # Generate deterministic embedding
            np.random.seed(seed)
            emb = np.random.randn(self.embedding_dim).astype(np.float32)
            # Normalize
            emb = emb / (np.linalg.norm(emb) + 1e-6)

            embeddings.append(emb)

        embeddings = np.stack(embeddings)
        return mx.array(embeddings)

    def pool_to_single_vector(self, embeddings: mx.array) -> mx.array:
        """
        Pool batch embeddings to single vector via mean pooling.

        Args:
            embeddings: MLX array of shape [batch_size, embedding_dim]
                        or [batch_size, seq_len, embedding_dim]

        Returns:
            Mean pooled embedding of shape [embedding_dim]
        """
        if len(embeddings.shape) == 2:
            # Already [batch, dim], just take mean across batch
            return mx.mean(embeddings, axis=0)
        elif len(embeddings.shape) == 3:
            # [batch, seq, dim], flatten and pool
            return mx.mean(embeddings.reshape(embeddings.shape[0] * embeddings.shape[1], -1), axis=0)
        else:
            raise ValueError(f"Unexpected embedding shape: {embeddings.shape}")

    def get_embedding_dim(self) -> int:
        """Get dimension of embeddings."""
        return self.embedding_dim
