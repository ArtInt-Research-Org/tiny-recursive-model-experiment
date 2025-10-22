"""
Qwen3-VL-4B vision embedder for extracting image embeddings.
Frozen embedder using pre-trained Qwen3-VL model via MLX-LM.
"""

from typing import List, Optional
from contextlib import nullcontext
from PIL import Image
import mlx.core as mx
import numpy as np
import logging


logger = logging.getLogger(__name__)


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
        """Load Qwen VLM model using MLX-VLM (preferred) or fallback to MLX-LM."""
        # Try MLX-VLM first
        try:
            from mlx_vlm import load as load_vlm
            logger.info(f"Loading {self.model_name} with MLX-VLM...")
            self.model, self.processor = load_vlm(self.model_name)
            self.backend = "vlm"
            logger.info("✅ Model loaded successfully with MLX-VLM")
            self.vision_encoder = getattr(self.model, 'vision_tower', None)
            return
        except Exception as vlm_err:
            logger.warning(f"MLX-VLM load failed ({vlm_err}). Falling back to MLX-LM...")

        # Fallback to MLX-LM
        try:
            import mlx_lm
            logger.info(f"Loading {self.model_name} with MLX-LM...")
            self.model, self.processor = mlx_lm.load(self.model_name)
            self.backend = "lm"
            logger.info("✅ Model loaded successfully with MLX-LM")
            self.vision_encoder = getattr(self.model, 'vision_tower', None)
        except Exception as lm_err:
            raise RuntimeError(
                f"Failed to load model. MLX-VLM error: {vlm_err}; MLX-LM error: {lm_err}"
            )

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
            # Preprocess images; MLX-VLM currently supports only PyTorch tensors
            return_type = "pt" if getattr(self, 'backend', None) == "vlm" else "np"

            if hasattr(self.processor, 'image_processor'):
                processed = self.processor.image_processor(images=images, return_tensors=return_type)
            elif hasattr(self.processor, 'process'):
                processed = self.processor.process(images=images, return_tensors=return_type)
            elif callable(getattr(self.processor, '__call__', None)):
                processed = self.processor(images=images, return_tensors=return_type)
            else:
                raise RuntimeError("Processor does not support image preprocessing (no image_processor/process/callable)")

            # Convert processed payload to a plain mapping
            processed_map = {}
            if isinstance(processed, dict) or hasattr(processed, 'items'):
                try:
                    processed_map = dict(processed)
                except Exception:
                    processed_map = {}
                    for k in getattr(processed, 'keys', lambda: [])():
                        try:
                            processed_map[k] = processed[k]
                        except Exception:
                            pass
            else:
                # Extract known attributes from BatchFeature-like objects
                for k in ('pixel_values', 'grid_thw', 'image_grid_thw'):
                    if hasattr(processed, k):
                        processed_map[k] = getattr(processed, k)

            # Build MLX-ready inputs
            def to_mx(val):
                try:
                    import torch  # type: ignore
                    if isinstance(val, torch.Tensor):
                        return mx.array(val.detach().cpu().numpy())
                except Exception:
                    pass
                try:
                    return mx.array(val)
                except Exception:
                    return val

            inputs_mx = {}
            if 'pixel_values' in processed_map:
                inputs_mx['pixel_values'] = to_mx(processed_map['pixel_values'])
            else:
                raise RuntimeError("Image preprocessing failed: no pixel_values returned")

            # grid_thw may be named differently; normalize to 'grid_thw'
            if 'grid_thw' in processed_map:
                inputs_mx['grid_thw'] = to_mx(processed_map['grid_thw'])
            elif 'image_grid_thw' in processed_map:
                inputs_mx['grid_thw'] = to_mx(processed_map['image_grid_thw'])

            logger.debug(f"inputs keys: {list(inputs_mx.keys())}")
            if hasattr(inputs_mx['pixel_values'], 'shape'):
                logger.debug(f"pixel_values shape: {inputs_mx['pixel_values'].shape}")

            # Get embeddings from the vision encoder or model
            with mx.no_grad() if hasattr(mx, 'no_grad') else nullcontext():
                vision_embeds = None
                if getattr(self, 'vision_encoder', None) is not None:
                    # Prefer keyword invocation
                    try:
                        vision_embeds = self.vision_encoder(**inputs_mx)
                    except Exception:
                        # Try positional fallback
                        try:
                            vision_embeds = self.vision_encoder(
                                inputs_mx.get('pixel_values'),
                                inputs_mx.get('grid_thw')
                            )
                        except Exception:
                            vision_embeds = None
                if vision_embeds is None:
                    # Try full model forward with inputs dict
                    try:
                        vision_embeds = self.model(**inputs_mx)
                    except Exception:
                        if hasattr(self.model, 'vision_tower'):
                            try:
                                vision_embeds = self.model.vision_tower(**inputs_mx)
                            except Exception:
                                vision_embeds = self.model.vision_tower(
                                    inputs_mx.get('pixel_values'),
                                    inputs_mx.get('grid_thw')
                                )
                        else:
                            raise

            # Normalize outputs to an array
            if isinstance(vision_embeds, tuple):
                vision_embeds = vision_embeds[0]
            elif isinstance(vision_embeds, dict):
                if 'last_hidden_state' in vision_embeds:
                    vision_embeds = vision_embeds['last_hidden_state']
                elif 'image_features' in vision_embeds:
                    vision_embeds = vision_embeds['image_features']

            # Pool sequence dimension if present → [batch, dim]
            if hasattr(vision_embeds, 'shape') and len(vision_embeds.shape) == 3:
                pooled = mx.mean(vision_embeds, axis=1)
            else:
                pooled = vision_embeds

            logger.debug(f"embeddings shape (post-pool): {pooled.shape}")
            return pooled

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
