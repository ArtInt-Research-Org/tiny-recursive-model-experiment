"""
TRM-style recursive reasoning in pure embedding space.
Faithful replication using pre-trained components.
"""

from typing import Tuple, Dict, Any, List
import mlx.core as mx
import logging

logger = logging.getLogger(__name__)


class TRMRecursiveReasoning:
    """
    Pure embedding-space recursive reasoning.
    Faithful TRM replication with pre-trained components.
    """

    def __init__(
        self,
        embedder,  # QwenEmbedder
        projector,  # DimensionProjector
        refiner,    # SimpleTransformerRefiner
        decoder,    # FixedSizeDecoder or PositionalDecoder
        num_recursions: int = 16,
        num_sub_iterations: int = 6
    ):
        """
        Initialize TRM recursive reasoner.

        Args:
            embedder: Vision embedder (Qwen)
            projector: Dimension projector (2048 -> 768)
            refiner: Embedding refiner (transformer)
            decoder: Embedding decoder
            num_recursions: Number of main recursion steps (N in TRM paper)
            num_sub_iterations: Number of sub-iterations for z (n in TRM paper)
        """
        self.embedder = embedder
        self.projector = projector
        self.refiner = refiner
        self.decoder = decoder
        self.N = num_recursions  # Main recursion steps
        self.n = num_sub_iterations  # Sub-iterations for z

    def solve(
        self,
        task
    ) -> Tuple[List[List[int]], Dict[str, Any]]:
        """
        Solve ARC task with TRM-style recursion.

        Algorithm (matches TRM paper):
        1. Encode: images → x (2048-dim)
        2. Project: x → x (768-dim to match refiner)
        3. Initialize: y=0, z=0 (both 768-dim)
        4. Recurse (16 iterations):
           - Update z: 6 sub-iterations
           - Update y: 1 iteration
        5. Decode: y → grid (ONLY at end)

        Args:
            task: ARCTask object with train/test examples

        Returns:
            (predicted_grid, metadata)
        """
        try:
            # [STEP 1] Encode task to embedding
            logger.info(f"Encoding task {task.task_id}")
            x = self._encode_task(task)  # [2048]
            logger.info(f"  Initial x norm: {float(mx.linalg.norm(x)):.4f}")

            # [STEP 2] Project to refiner dimension
            x = self.projector(x)  # [768]
            logger.info(f"  Projected x norm: {float(mx.linalg.norm(x)):.4f}")

            # [STEP 3] Initialize states
            hidden_dim = 768
            y = mx.zeros((hidden_dim,))  # Answer embedding
            z = mx.zeros((hidden_dim,))  # Latent embedding

            logger.info(f"  Initialized y and z (both zero)")

            # Metadata tracking
            metadata = {
                'task_id': task.task_id,
                'z_norms': [],
                'y_norms': [],
                'z_changes': [],
                'y_changes': []
            }

            # [STEP 4] Recursive refinement (like TRM)
            logger.info(f"Starting {self.N} recursion steps with {self.n} sub-iterations per z update")

            for recursion_step in range(self.N):
                # Update latent z (n sub-iterations)
                z_prev_norm = float(mx.linalg.norm(z))

                for sub_iter in range(self.n):
                    # Concatenate inputs: [x, y, z]
                    concat_input = mx.concatenate([x, y, z], axis=0)

                    # Add batch dim for refiner: [1, 3, 768]
                    concat_input = concat_input.reshape(1, 3, hidden_dim)

                    # Refine z
                    refined = self.refiner(concat_input)  # [1, 3, 768]

                    # Extract updated z (last position in sequence)
                    z = refined[0, 2, :]

                # Update answer y (once per recursion)
                y_prev_norm = float(mx.linalg.norm(y))

                concat_for_y = mx.concatenate([y, z], axis=0)
                concat_for_y = concat_for_y.reshape(1, 2, hidden_dim)

                refined_y = self.refiner(concat_for_y)

                y = refined_y[0, 1, :]  # Take last position (y slot)

                # Track evolution
                z_norm = float(mx.linalg.norm(z))
                y_norm = float(mx.linalg.norm(y))
                z_change = z_norm - z_prev_norm
                y_change = y_norm - y_prev_norm

                metadata['z_norms'].append(z_norm)
                metadata['y_norms'].append(y_norm)
                metadata['z_changes'].append(z_change)
                metadata['y_changes'].append(y_change)

                if (recursion_step + 1) % 4 == 0:
                    logger.debug(
                        f"  Step {recursion_step + 1}/{self.N}: "
                        f"z_norm={z_norm:.4f} (+{z_change:+.4f}), "
                        f"y_norm={y_norm:.4f} (+{y_change:+.4f})"
                    )

                # NO DECODING HERE - stay in pure embedding space

            logger.info(f"Recursion complete. Final y norm: {metadata['y_norms'][-1]:.4f}")

            # [STEP 5] Decode ONCE at the end
            expected_shape = self._get_target_shape(task)
            logger.info(f"Decoding to grid {expected_shape}")

            predicted_grid = self.decoder.decode(y, expected_shape)

            logger.info(f"✅ Task {task.task_id} solved")
            return predicted_grid, metadata

        except Exception as e:
            logger.error(f"❌ Failed to solve task {task.task_id}: {e}")
            raise

    def _encode_task(self, task) -> mx.array:
        """
        Encode entire task (train examples + test input) to single embedding.

        Args:
            task: ARCTask with train/test examples

        Returns:
            x: Problem embedding [2048]
        """
        from src.utils.grid_utils import grid_to_image

        images = []

        # Add all training pairs
        for i, example in enumerate(task.train):
            images.append(grid_to_image(example['input']))
            images.append(grid_to_image(example['output']))
            logger.debug(f"  Added train pair {i+1}")

        # Add test input
        images.append(grid_to_image(task.test[0]['input']))
        logger.debug(f"  Added test input")

        logger.debug(f"  Total images: {len(images)}")

        # Get embeddings from Qwen3-VL
        embeddings = self.embedder.encode_images(images)
        logger.debug(f"  Embeddings shape: {embeddings.shape}")

        # Pool all images to single problem embedding
        if len(embeddings.shape) == 2:
            # Already [batch, dim]
            x = mx.mean(embeddings, axis=0)
        elif len(embeddings.shape) == 3:
            # [batch, seq_len, dim], flatten and pool
            x = mx.mean(embeddings.reshape(embeddings.shape[0] * embeddings.shape[1], -1), axis=0)
        else:
            raise ValueError(f"Unexpected embedding shape: {embeddings.shape}")

        return x

    def _get_target_shape(self, task) -> Tuple[int, int]:
        """Get expected output grid shape from test input."""
        test_input = task.test[0]['input']
        h = len(test_input)
        w = len(test_input[0]) if test_input else 0
        return (h, w)
