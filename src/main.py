#!/usr/bin/env python3
"""
Main script for TRM pure embedding-space experiment.
Runs baseline and recursive evaluation on ARC-AGI.
"""

import sys
import json
import time
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import argparse
from tqdm import tqdm

import mlx.core as mx

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler('logs/trm_pure.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def setup_models(use_mock: bool = True):
    """Load all required models."""
    logger.info("Setting up models...")

    from src.models.embedding_refiner import SimpleTransformerRefiner
    from src.models.projection import DimensionProjector
    from src.models.embedding_decoder import FixedSizeDecoder

    if use_mock:
        from src.models.mock_embedder import MockEmbedder
        embedder = MockEmbedder(embedding_dim=2048)
        input_dim = 2048
        logger.info("Using MockEmbedder for testing")
    else:
        from src.models.qwen_embedder import QwenEmbedder
        embedder = QwenEmbedder()
        # Detect actual embedding dimension from embedder (e.g., 2048 or 2560)
        try:
            input_dim = int(embedder.get_embedding_dim())
        except Exception:
            input_dim = 2048
        logger.info(f"Detected embedder dimension: {input_dim}")

    projector = DimensionProjector(input_dim=input_dim, output_dim=768)
    refiner = SimpleTransformerRefiner(dim=768, num_layers=2)
    decoder = FixedSizeDecoder(embedding_dim=768)

    logger.info("✅ All models loaded")
    return embedder, projector, refiner, decoder


def solve_baseline(
    task,
    embedder,
    projector,
    decoder
) -> List[List[int]]:
    """
    Baseline: Encode and decode directly (no recursion).

    Args:
        task: ARCTask
        embedder: Vision embedder
        projector: Dimension projector
        decoder: Embedding decoder

    Returns:
        Predicted grid
    """
    from src.utils.grid_utils import grid_to_image

    images = []
    for example in task.train:
        images.append(grid_to_image(example['input']))
        images.append(grid_to_image(example['output']))
    images.append(grid_to_image(task.test[0]['input']))

    # Encode
    embeddings = embedder.encode_images(images)
    if len(embeddings.shape) == 3:
        embeddings = embeddings.reshape(embeddings.shape[0] * embeddings.shape[1], -1)
    x = mx.mean(embeddings, axis=0)

    # Project
    y = projector(x)

    # Decode
    expected_shape = (len(task.test[0]['input']), len(task.test[0]['input'][0]))
    grid = decoder.decode(y, expected_shape)

    return grid


def solve_recursive(
    task,
    embedder,
    projector,
    refiner,
    decoder,
    num_recursions: int = 16
):
    """
    Recursive solver using TRM architecture.

    Args:
        task: ARCTask
        embedder, projector, refiner, decoder: Model components
        num_recursions: Number of recursion steps

    Returns:
        (predicted_grid, metadata)
    """
    from src.models.trm_recursive import TRMRecursiveReasoning

    trm = TRMRecursiveReasoning(
        embedder, projector, refiner, decoder,
        num_recursions=num_recursions,
        num_sub_iterations=6
    )

    return trm.solve(task)


def evaluate_method(
    method: str,
    dataset,
    embedder,
    projector,
    refiner,
    decoder,
    num_tasks: Optional[int] = None,
    num_recursions: int = 16
) -> Dict[str, Any]:
    """
    Evaluate a method on ARC-AGI tasks.

    Args:
        method: 'baseline' or 'recursive'
        dataset: ARCDataset
        Models and parameters...

    Returns:
        Results dictionary
    """
    from src.utils.grid_utils import grids_equal

    results = {
        'method': method,
        'num_tasks': 0,
        'correct': 0,
        'accuracy': 0.0,
        'avg_time': 0.0,
        'task_results': []
    }

    # num_tasks = 0 means all tasks
    all_tasks = list(dataset)
    if num_tasks and num_tasks > 0:
        tasks = all_tasks[:num_tasks]
    else:
        tasks = all_tasks
    total_time = 0

    logger.info(f"Evaluating {method} on {len(tasks)} tasks...")

    for task in tqdm(tasks, desc=f"{method.upper()} Eval"):
        start_time = time.time()

        try:
            if method == 'baseline':
                prediction = solve_baseline(task, embedder, projector, decoder)
                metadata = {}
            else:  # recursive
                prediction, metadata = solve_recursive(
                    task, embedder, projector, refiner, decoder,
                    num_recursions=num_recursions
                )

            # Compare to expected output
            expected = task.test[0].get('output')
            if expected is None:
                # No ground truth in this set
                correct = False
                logger.debug(f"Task {task.task_id}: No ground truth")
            else:
                correct = grids_equal(prediction, expected)

            elapsed = time.time() - start_time
            total_time += elapsed

            results['task_results'].append({
                'task_id': task.task_id,
                'correct': correct,
                'time': elapsed,
                'metadata': metadata
            })

            if correct:
                results['correct'] += 1

        except Exception as e:
            logger.error(f"Error on task {task.task_id}: {e}")
            elapsed = time.time() - start_time
            total_time += elapsed
            results['task_results'].append({
                'task_id': task.task_id,
                'correct': False,
                'time': elapsed,
                'error': str(e)
            })

        # Clear cache after each task (MLX >= 0.20)
        mx.clear_cache()

    results['num_tasks'] = len(tasks)
    results['accuracy'] = results['correct'] / len(tasks) * 100 if tasks else 0
    results['avg_time'] = total_time / len(tasks) if tasks else 0

    logger.info(
        f"\n{'='*50}"
        f"\n{method.upper()} Results:"
        f"\n  Accuracy: {results['accuracy']:.2f}% ({results['correct']}/{results['num_tasks']})"
        f"\n  Avg Time: {results['avg_time']:.2f}s"
        f"\n  Total Time: {total_time:.1f}s"
        f"\n{'='*50}"
    )

    return results


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='TRM Pure Embedding Experiment')
    parser.add_argument(
        '--method',
        choices=['baseline', 'recursive', 'all'],
        default='all',
        help='Which method to run'
    )
    parser.add_argument(
        '--num-tasks',
        type=int,
        default=50,
        help='Number of tasks to evaluate (default: 50, use 0 for all)'
    )
    parser.add_argument(
        '--num-recursions',
        type=int,
        default=16,
        help='Number of recursion steps for recursive method'
    )
    parser.add_argument(
        '--dataset',
        default='data/ARC-AGI/data/evaluation',
        help='Path to ARC dataset directory'
    )
    parser.add_argument(
        '--no-mock',
        action='store_true',
        help='Use real Qwen embedder instead of mock (slower, downloads model)'
    )

    args = parser.parse_args()

    logger.info("="*60)
    logger.info("TRM Pure Embedding-Space Recursive Reasoning Experiment")
    logger.info("="*60)

    # Load dataset
    logger.info(f"Loading dataset from {args.dataset}...")
    import sys
    sys.path.insert(0, '.')
    from src.utils.arc_loader import ARCDataset

    # Try to load from directory or individual files
    dataset_path = Path(args.dataset)
    if dataset_path.is_dir():
        # Load individual JSON files
        task_files = list(dataset_path.glob('*.json'))
        logger.info(f"Found {len(task_files)} task files")
        # Create a simple dataset object
        dataset = ARCDataset(str(task_files[0]))  # Dummy init
        from src.utils.arc_loader import ARCTask
        dataset.tasks = {}
        for f in task_files:
            with open(f) as fp:
                task_data = json.load(fp)
                task_id = f.stem
                dataset.tasks[task_id] = ARCTask(
                    task_id=task_id,
                    train=task_data.get('train', []),
                    test=task_data.get('test', [])
                )
        logger.info(f"✅ Loaded {len(dataset.tasks)} tasks")
    else:
        # Load from JSON file
        dataset = ARCDataset(str(dataset_path))
        dataset.load()

    # Setup models
    use_mock = not args.no_mock
    embedder, projector, refiner, decoder = setup_models(use_mock=use_mock)

    # Run evaluation
    all_results = {}

    if args.method in ['baseline', 'all']:
        logger.info("\n" + "="*60)
        logger.info("BASELINE EVALUATION (no recursion)")
        logger.info("="*60)
        baseline_results = evaluate_method(
            'baseline',
            dataset,
            embedder, projector, refiner, decoder,
            num_tasks=args.num_tasks
        )
        all_results['baseline'] = baseline_results

        # Save baseline results
        results_file = f'results/baseline/results_{args.num_tasks or "all"}.json'
        Path(results_file).parent.mkdir(parents=True, exist_ok=True)
        with open(results_file, 'w') as f:
            json.dump(baseline_results, f, indent=2)
        logger.info(f"Baseline results saved to {results_file}")

    if args.method in ['recursive', 'all']:
        logger.info("\n" + "="*60)
        logger.info(f"RECURSIVE EVALUATION ({args.num_recursions} steps)")
        logger.info("="*60)
        recursive_results = evaluate_method(
            'recursive',
            dataset,
            embedder, projector, refiner, decoder,
            num_tasks=args.num_tasks,
            num_recursions=args.num_recursions
        )
        all_results['recursive'] = recursive_results

        # Save recursive results
        results_file = f'results/recursive/results_{args.num_tasks or "all"}.json'
        Path(results_file).parent.mkdir(parents=True, exist_ok=True)
        with open(results_file, 'w') as f:
            json.dump(recursive_results, f, indent=2)
        logger.info(f"Recursive results saved to {results_file}")

    # Compare if both methods ran
    if len(all_results) == 2:
        logger.info("\n" + "="*60)
        logger.info("COMPARISON")
        logger.info("="*60)
        baseline_acc = all_results['baseline']['accuracy']
        recursive_acc = all_results['recursive']['accuracy']
        improvement = recursive_acc - baseline_acc
        logger.info(f"Baseline Accuracy:  {baseline_acc:.2f}%")
        logger.info(f"Recursive Accuracy: {recursive_acc:.2f}%")
        logger.info(f"Improvement:        {improvement:+.2f}%")

        baseline_time = all_results['baseline']['avg_time']
        recursive_time = all_results['recursive']['avg_time']
        logger.info(f"\nBaseline Avg Time:  {baseline_time:.2f}s")
        logger.info(f"Recursive Avg Time: {recursive_time:.2f}s")
        logger.info(f"Slowdown:           {recursive_time/baseline_time:.1f}x")

    logger.info("\n" + "="*60)
    logger.info("✅ Evaluation complete!")
    logger.info("="*60)


if __name__ == '__main__':
    main()
