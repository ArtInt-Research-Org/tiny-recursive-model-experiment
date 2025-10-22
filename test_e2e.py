#!/usr/bin/env python3
"""
End-to-end test of TRM pipeline on a single task.
"""

import sys
import json
import time
from pathlib import Path

sys.path.insert(0, '.')

def main():
    print("\n" + "="*60)
    print("END-TO-END TEST: TRM Pure Embedding-Space Pipeline")
    print("="*60 + "\n")

    # Load a single task
    print("[1/5] Loading task...")
    dataset_path = Path('data/ARC-AGI/data/evaluation')
    task_file = list(dataset_path.glob('*.json'))[0]

    with open(task_file) as f:
        task_data = json.load(f)

    from src.utils.arc_loader import ARCTask
    task = ARCTask(
        task_id=task_file.stem,
        train=task_data.get('train', []),
        test=task_data.get('test', [])
    )
    print(f"✅ Loaded task: {task.task_id}")
    print(f"   Train examples: {len(task.train)}")
    print(f"   Test input size: {len(task.test[0]['input'])}x{len(task.test[0]['input'][0])}")

    # Load models
    print("\n[2/5] Loading models...")
    start = time.time()

    from src.models.mock_embedder import MockEmbedder
    from src.models.embedding_refiner import SimpleTransformerRefiner
    from src.models.projection import DimensionProjector
    from src.models.embedding_decoder import FixedSizeDecoder

    # Use mock embedder for quick testing
    embedder = MockEmbedder(embedding_dim=2048)
    print(f"✅ Mock embedder loaded ({time.time()-start:.1f}s)")

    projector = DimensionProjector(input_dim=2048, output_dim=768)
    refiner = SimpleTransformerRefiner(dim=768, num_layers=2)
    decoder = FixedSizeDecoder(embedding_dim=768)
    print(f"✅ All models loaded ({time.time()-start:.1f}s total)")

    # Test baseline (no recursion)
    print("\n[3/5] Testing BASELINE (no recursion)...")
    start = time.time()

    try:
        from src.utils.grid_utils import grid_to_image
        import mlx.core as mx

        # Encode
        images = []
        for example in task.train:
            images.append(grid_to_image(example['input']))
            images.append(grid_to_image(example['output']))
        images.append(grid_to_image(task.test[0]['input']))

        embeddings = embedder.encode_images(images)
        if len(embeddings.shape) == 3:
            embeddings = embeddings.reshape(embeddings.shape[0] * embeddings.shape[1], -1)
        x = mx.mean(embeddings, axis=0)

        # Project
        y = projector(x)

        # Decode
        expected_shape = (len(task.test[0]['input']), len(task.test[0]['input'][0]))
        prediction = decoder.decode(y, expected_shape)

        elapsed = time.time() - start
        print(f"✅ Baseline complete ({elapsed:.2f}s)")
        print(f"   Predicted grid: {len(prediction)}x{len(prediction[0])}")

    except Exception as e:
        print(f"❌ Baseline failed: {e}")
        import traceback
        traceback.print_exc()
        return

    # Test recursive (with recursion)
    print("\n[4/5] Testing RECURSIVE (16 steps)...")
    start = time.time()

    try:
        from src.models.trm_recursive import TRMRecursiveReasoning

        trm = TRMRecursiveReasoning(
            embedder, projector, refiner, decoder,
            num_recursions=2,  # Just 2 for quick test
            num_sub_iterations=2  # Just 2 for quick test
        )

        prediction, metadata = trm.solve(task)

        elapsed = time.time() - start
        print(f"✅ Recursive complete ({elapsed:.2f}s)")
        print(f"   Predicted grid: {len(prediction)}x{len(prediction[0])}")
        print(f"   Final y norm: {metadata['y_norms'][-1]:.4f}")
        print(f"   Y norms evolution: {[f'{n:.3f}' for n in metadata['y_norms'][:5]]}")

    except Exception as e:
        print(f"❌ Recursive failed: {e}")
        import traceback
        traceback.print_exc()
        return

    # Compare to ground truth
    print("\n[5/5] Comparing to ground truth...")

    if 'output' in task.test[0]:
        from src.utils.grid_utils import grids_equal
        expected = task.test[0]['output']

        from src.utils.grid_utils import grids_equal
        baseline_correct = grids_equal(prediction, expected)

        print(f"   Expected: {len(expected)}x{len(expected[0])}")
        print(f"   Predicted: {len(prediction)}x{len(prediction[0])}")
        print(f"   Correct: {baseline_correct}")
    else:
        print("   No ground truth available for comparison")

    print("\n" + "="*60)
    print("✅ END-TO-END TEST COMPLETE!")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
