"""
Dimension projection utilities.
Projects embeddings from one dimension to another (e.g., 2048 -> 768).
"""

import mlx.core as mx
import mlx.nn as nn


class DimensionProjector(nn.Module):
    """
    Project embeddings from one dimension to another.
    Used to match Qwen embeddings (2048) to refiner dimension (768).
    """

    def __init__(self, input_dim: int = 2048, output_dim: int = 768):
        """
        Initialize projector.

        Args:
            input_dim: Input embedding dimension (e.g., 2048 from Qwen)
            output_dim: Output embedding dimension (e.g., 768 for refiner)
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        # Linear projection layer
        self.linear = nn.Linear(input_dim, output_dim)

    def __call__(self, x: mx.array) -> mx.array:
        """
        Project embeddings.

        Args:
            x: Input embeddings [batch, input_dim] or [input_dim]

        Returns:
            Projected embeddings [batch, output_dim] or [output_dim]
        """
        return self.linear(x)


class IdentityProjector(nn.Module):
    """
    Identity projector - returns input unchanged.
    Used when dimensions already match.
    """

    def __init__(self, dim: int = 768):
        """Initialize identity projector."""
        super().__init__()
        self.dim = dim

    def __call__(self, x: mx.array) -> mx.array:
        """Return input unchanged."""
        return x
