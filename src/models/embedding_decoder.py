"""
Embedding decoder - convert final answer embedding to ARC grid.
Decodes 768-dim vector to variable-size grid of 10 colors.
"""

from typing import List, Tuple
import math
import mlx.core as mx
import mlx.nn as nn


class FixedSizeDecoder:
    """
    Decode embedding to fixed max size grid, then crop to actual size.
    Strategy: Project to 30×30×10 logits, argmax, crop.
    """

    def __init__(
        self,
        embedding_dim: int = 768,
        max_grid_size: int = 30,
        vocab_size: int = 10
    ):
        """
        Initialize decoder.

        Args:
            embedding_dim: Input embedding dimension (768)
            max_grid_size: Maximum grid size (30×30)
            vocab_size: Number of colors (10)
        """
        self.embedding_dim = embedding_dim
        self.max_grid_size = max_grid_size
        self.vocab_size = vocab_size

        # Pre-compute projection matrix
        # Project from embedding_dim to (max_size × max_size × vocab_size)
        output_size = max_grid_size * max_grid_size * vocab_size
        self.projection_matrix = mx.random.normal(
            (embedding_dim, output_size),
            scale=1.0 / math.sqrt(embedding_dim)
        )

    def decode(
        self,
        embedding: mx.array,
        target_shape: Tuple[int, int]
    ) -> List[List[int]]:
        """
        Decode embedding to grid.

        Args:
            embedding: Answer embedding [embedding_dim]
            target_shape: (height, width) of output grid

        Returns:
            2D list of color indices (0-9)
        """
        h, w = target_shape

        # Project embedding to logits
        logits = embedding @ self.projection_matrix  # [max_size * max_size * 10]

        # Reshape to [max_size, max_size, vocab_size]
        logits = logits.reshape(
            self.max_grid_size,
            self.max_grid_size,
            self.vocab_size
        )

        # Argmax to get colors
        colors = mx.argmax(logits, axis=-1)  # [max_size, max_size]

        # Crop to target size
        colors = colors[:h, :w]

        # Convert to list
        grid = colors.tolist()

        return grid


class PositionalDecoder:
    """
    Decode using positional encodings.
    Each cell gets embedding + positional encoding, then projects to color.
    """

    def __init__(
        self,
        embedding_dim: int = 768,
        vocab_size: int = 10
    ):
        """
        Initialize decoder with positional encoding.

        Args:
            embedding_dim: Input embedding dimension
            vocab_size: Number of colors
        """
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size

    def decode(
        self,
        embedding: mx.array,
        target_shape: Tuple[int, int]
    ) -> List[List[int]]:
        """
        Decode with positional encodings.

        Args:
            embedding: Answer embedding [embedding_dim]
            target_shape: (height, width) of output grid

        Returns:
            2D list of color indices (0-9)
        """
        h, w = target_shape
        num_cells = h * w

        # Get positional encodings
        pos_enc = self._get_2d_positional_encoding(h, w)  # [h*w, embedding_dim]

        # Repeat embedding for each cell
        embedding_repeated = mx.tile(embedding, (num_cells, 1))  # [h*w, embedding_dim]

        # Combine embedding + position
        combined = embedding_repeated + pos_enc  # [h*w, embedding_dim]

        # Project to color logits
        proj_matrix = mx.random.normal(
            (self.embedding_dim, self.vocab_size),
            scale=1.0 / math.sqrt(self.embedding_dim)
        )
        logits = combined @ proj_matrix  # [h*w, vocab_size]

        # Argmax to get colors
        colors = mx.argmax(logits, axis=-1)  # [h*w]

        # Reshape to grid
        grid = colors.reshape(h, w).tolist()

        return grid

    def _get_2d_positional_encoding(self, h: int, w: int) -> mx.array:
        """
        Generate 2D sinusoidal positional encoding.

        Args:
            h: Height
            w: Width

        Returns:
            [h*w, embedding_dim] positional encoding
        """
        dim = self.embedding_dim
        num_cells = h * w

        # Create position indices
        positions = []
        for i in range(h):
            for j in range(w):
                positions.append([i / max(h, 1), j / max(w, 1)])

        positions = mx.array(positions, dtype=mx.float32)  # [h*w, 2]

        # Sinusoidal encoding
        div_term = mx.exp(
            mx.arange(0, dim, 2, dtype=mx.float32) * -(math.log(10000.0) / dim)
        )

        pe = mx.zeros((num_cells, dim))

        # Apply sinusoidal function
        pe_sin = mx.sin(positions[:, 0:1] * div_term)
        pe_cos = mx.cos(positions[:, 1:2] * div_term)

        # Interleave
        pe = mx.zeros((num_cells, dim))
        if dim > positions.shape[1]:
            # Fill sin and cos into even/odd indices
            min_cols = min(pe_sin.shape[1], dim // 2)
            pe[:, 0:min_cols] = pe_sin[:, :min_cols]
            if dim - min_cols > 0:
                pe[:, min_cols:min_cols + min(pe_cos.shape[1], dim - min_cols)] = \
                    pe_cos[:, :min(pe_cos.shape[1], dim - min_cols)]

        return pe


class LearnableDecoder(nn.Module):
    """
    Learnable decoder - projects embedding to grid through MLP.
    More flexible but adds learnable parameters.
    """

    def __init__(
        self,
        embedding_dim: int = 768,
        max_grid_size: int = 30,
        vocab_size: int = 10,
        hidden_dim: int = 1024
    ):
        """
        Initialize learnable decoder.

        Args:
            embedding_dim: Input embedding dimension
            max_grid_size: Maximum grid size
            vocab_size: Number of colors
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self.max_grid_size = max_grid_size
        self.vocab_size = vocab_size

        output_size = max_grid_size * max_grid_size * vocab_size

        # MLP: embedding -> logits
        self.decoder_mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_size)
        )

    def __call__(
        self,
        embedding: mx.array,
        target_shape: Tuple[int, int]
    ) -> mx.array:
        """
        Decode embedding to logits.

        Args:
            embedding: [embedding_dim]
            target_shape: (height, width)

        Returns:
            Logits [h, w, vocab_size]
        """
        h, w = target_shape

        # Project to logits
        logits = self.decoder_mlp(embedding)

        # Reshape
        logits = logits.reshape(
            self.max_grid_size,
            self.max_grid_size,
            self.vocab_size
        )

        # Crop and return
        return logits[:h, :w, :]
