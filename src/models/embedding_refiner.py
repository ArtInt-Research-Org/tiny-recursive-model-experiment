"""
Embedding refinement network - simple transformer for recursive refinement.
This network transforms embeddings in pure embedding space (no text generation).
"""

from typing import Optional
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np


class TransformerLayer(nn.Module):
    """Single transformer layer with attention and MLP."""

    def __init__(self, dim: int = 768, num_heads: int = 8, expansion: int = 4):
        """
        Initialize transformer layer.

        Args:
            dim: Embedding dimension
            num_heads: Number of attention heads
            expansion: MLP expansion ratio
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads

        # Multi-head attention
        self.attention = nn.MultiHeadAttention(
            dims=dim,
            num_heads=num_heads
        )

        # Layer norms
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)

        # MLP
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * expansion),
            nn.GELU(),
            nn.Linear(dim * expansion, dim)
        )

    def __call__(self, x: mx.array) -> mx.array:
        """
        Forward pass with residual connections.

        Args:
            x: [batch, seq_len, dim]

        Returns:
            [batch, seq_len, dim]
        """
        # Self-attention with residual
        x_norm = self.ln1(x)
        attn_out = self.attention(x_norm, x_norm, x_norm)
        x = x + attn_out

        # MLP with residual
        x_norm = self.ln2(x)
        mlp_out = self.mlp(x_norm)
        x = x + mlp_out

        return x


class SimpleTransformerRefiner(nn.Module):
    """
    Simple transformer for embedding refinement.
    Used in recursion loop to iteratively refine embeddings.
    """

    def __init__(
        self,
        dim: int = 768,
        num_layers: int = 2,
        num_heads: int = 8,
        expansion: int = 4
    ):
        """
        Initialize refiner.

        Args:
            dim: Embedding dimension
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            expansion: MLP expansion ratio
        """
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers

        # Stack of transformer layers
        self.layers = [
            TransformerLayer(dim, num_heads, expansion)
            for _ in range(num_layers)
        ]

    def __call__(self, x: mx.array) -> mx.array:
        """
        Refine embeddings through transformer layers.

        Args:
            x: Concatenated embeddings [batch, seq_len, dim]
               where seq_len typically = 3 (for x, y, z) or 2 (for y, z)

        Returns:
            Refined embedding [batch, seq_len, dim]
        """
        # Pass through transformer layers
        for layer in self.layers:
            x = layer(x)

        return x


class IdentityRefiner(nn.Module):
    """
    Identity refiner - for baseline/debugging.
    Just returns input unchanged.
    """

    def __call__(self, x: mx.array) -> mx.array:
        """Return input unchanged."""
        return x


class MLPRefiner(nn.Module):
    """
    Simple MLP refiner - for lighter-weight option.
    """

    def __init__(self, dim: int = 768, hidden_dim: int = 2048):
        """
        Initialize MLP refiner.

        Args:
            dim: Embedding dimension
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

    def __call__(self, x: mx.array) -> mx.array:
        """
        Refine via MLP.

        Args:
            x: [batch, seq_len, dim]

        Returns:
            [batch, seq_len, dim]
        """
        # Reshape to [batch * seq_len, dim] for MLP
        original_shape = x.shape
        x_flat = x.reshape(-1, x.shape[-1])

        # Apply MLP
        x_refined = self.mlp(x_flat)

        # Reshape back
        x_refined = x_refined.reshape(original_shape)

        return x_refined
