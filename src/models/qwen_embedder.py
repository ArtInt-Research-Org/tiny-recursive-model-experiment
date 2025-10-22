"""
Qwen3-VL-4B vision embedder for extracting image embeddings.
Frozen embedder using pre-trained Qwen3-VL model via MLX-LM.
"""

from typing import List, Optional
from contextlib import nullcontext
from PIL import Image
import mlx.core as mx
import numpy as np


class QwenEmbedder:
    """
    Extract vision embeddings from Qwen3-VL-4B.
    Uses MLX-LM to load model on macOS with Metal acceleration.
    """

    def __init__(self, model_name: str = "mlx-community/Qwen3-VL-4B-Instruct-8bit"):
        """
        Initialize Qwen embedder using MLX-LM.

        Args:
            model_name: Model identifier (MLX-compatible)
        """
        self.model_name = model_name
        self.model = None
        self.processor = None
        self._load_model()

    def _load_model(self) -> None:
        """Load Qwen model using mlx_lm which supports macOS Metal."""
        try:
            import mlx_lm
            print(f"Loading {self.model_name} with MLX-LM...")

            # Load model and processor
            self.model, self.processor = mlx_lm.load(self.model_name)
            print(f"✅ Model loaded successfully with MLX-LM")

        except Exception as e:
            raise RuntimeError(f"Failed to load model with mlx_lm: {e}")

    def encode_images(self, images: List[Image.Image]) -> mx.array:
        """
        Encode images to embeddings using the model.

        Args:
            images: List of PIL Images

        Returns:
            MLX array of shape [batch_size, embedding_dim]
        """
        if not images:
            raise ValueError("Empty image list")

        try:
            # Process images through processor
            inputs = self.processor(images=images, return_tensors="pt")

            # Move inputs to MLX arrays
            if isinstance(inputs, dict):
                inputs_mx = {}
                for k, v in inputs.items():
                    if hasattr(v, 'numpy'):
                        inputs_mx[k] = mx.array(v.numpy())
                    else:
                        inputs_mx[k] = mx.array(v)
            else:
                inputs_mx = mx.array(inputs)

            # Get embeddings from model
            with mx.no_grad() if hasattr(mx, 'no_grad') else nullcontext():
                # Get hidden states from model
                outputs = self.model(**inputs_mx if isinstance(inputs_mx, dict) else {'input_ids': inputs_mx})

                # Extract embeddings (typically last hidden state)
                if hasattr(outputs, 'last_hidden_state'):
                    embeddings = outputs.last_hidden_state
                elif isinstance(outputs, tuple):
                    embeddings = outputs[0]
                else:
                    embeddings = outputs

            return embeddings

        except Exception as e:
            raise RuntimeError(f"Failed to encode images: {e}")

    def pool_to_single_vector(self, embeddings: mx.array) -> mx.array:
        """
        Pool sequence/batch embeddings to single vector via mean pooling.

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
            # [batch, seq, dim], pool across batch and seq
            return mx.mean(embeddings.reshape(embeddings.shape[0] * embeddings.shape[1], -1), axis=0)
        else:
            raise ValueError(f"Unexpected embedding shape: {embeddings.shape}")

    def get_embedding_dim(self) -> int:
        """Get dimension of embeddings (e.g., 2048 for Qwen3-VL)."""
        try:
            # Create dummy image
            test_img = Image.new('RGB', (32, 32), color='red')

            # Get embedding
            emb = self.encode_images([test_img])

            if len(emb.shape) == 2:
                dim = emb.shape[-1]
            elif len(emb.shape) == 3:
                dim = emb.shape[-1]
            else:
                raise ValueError(f"Unexpected embedding shape: {emb.shape}")

            return dim

        except Exception as e:
            print(f"Warning: Failed to determine embedding dim: {e}")
            return 2048  # Default for Qwen3-VL
