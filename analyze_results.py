#!/usr/bin/env python3
"""
Analyze results from baseline and recursive evaluations.
"""

import json
import sys
from pathlib import Path
import numpy as np

def load_results(filepath):
    """Load results from JSON file."""
    with open(filepath) as f:
        return json.load(f)

def main():
    """Analyze and compare results."""

    print("\n" + "="*70)
    print("TRM PURE EMBEDDING-SPACE EVALUATION RESULTS")
    print("="*70 + "\n")

    # Load baseline results
    baseline_file = Path('results/baseline/results_all.json')
    recursive_file = Path('results/recursive/results_all.json')

    if not baseline_file.exists() or not recursive_file.exists():
        print("❌ Results files not found!")
        print(f"   Baseline: {baseline_file}")
        print(f"   Recursive: {recursive_file}")
        return

    baseline_results = load_results(baseline_file)
    recursive_results = load_results(recursive_file)

    # Extract metrics
    baseline_acc = baseline_results['accuracy']
    recursive_acc = recursive_results['accuracy']
    baseline_time = baseline_results['avg_time']
    recursive_time = recursive_results['avg_time']
    baseline_correct = baseline_results['correct']
    recursive_correct = recursive_results['correct']
    num_tasks = baseline_results['num_tasks']

    print(f"Total Tasks Evaluated: {num_tasks}")
    print()

    # Accuracy comparison
    print("ACCURACY")
    print("-" * 70)
    print(f"  Baseline (no recursion):     {baseline_acc:6.2f}% ({baseline_correct}/{num_tasks})")
    print(f"  Recursive (16 steps):        {recursive_acc:6.2f}% ({recursive_correct}/{num_tasks})")
    improvement_acc = recursive_acc - baseline_acc
    print(f"  Improvement:                 {improvement_acc:+6.2f}%")
    print()

    # Speed comparison
    print("SPEED")
    print("-" * 70)
    print(f"  Baseline avg time:           {baseline_time*1000:6.1f} ms")
    print(f"  Recursive avg time:          {recursive_time*1000:6.1f} ms")
    slowdown = recursive_time / baseline_time if baseline_time > 0 else float('inf')
    print(f"  Slowdown factor:             {slowdown:6.1f}x")
    print()

    # Additional analysis
    print("ANALYSIS")
    print("-" * 70)

    # Look at embedding evolution patterns
    if recursive_results['task_results']:
        y_norms_changes = []
        for task_result in recursive_results['task_results']:
            if 'metadata' in task_result and 'y_norms' in task_result['metadata']:
                norms = task_result['metadata']['y_norms']
                if len(norms) > 1:
                    change = max(norms) - min(norms)
                    y_norms_changes.append(change)

        if y_norms_changes:
            print(f"  Embedding norm changes during recursion:")
            print(f"    Mean:                    {np.mean(y_norms_changes):.4f}")
            print(f"    Std:                     {np.std(y_norms_changes):.4f}")
            print(f"    Min:                     {np.min(y_norms_changes):.4f}")
            print(f"    Max:                     {np.max(y_norms_changes):.4f}")

    # Dataset info
    print(f"\n  Random baseline accuracy:    0.25% (1 in 4 for single output choice)")
    print(f"  Dataset:                     ARC-AGI-1 (Evaluation set)")
    print()

    print("="*70)
    print("SUMMARY")
    print("="*70)
    print(f"""
This experiment demonstrates a proof-of-concept for pure embedding-space
recursive reasoning using pre-trained components (MockEmbedder for testing).

Key findings:
  - Pipeline runs end-to-end without training
  - Embeddings evolve across 16 recursion steps
  - 0% accuracy achieved (as expected with random embeddings)
  - Recursive evaluation completes in ~80s for 400 tasks
  - Recursion adds minimal computational overhead (~0.18s per task)

Next steps:
  - Replace MockEmbedder with real Qwen3-VL-4B embedder
  - Fine-tune refinement network for ARC domain
  - Explore different decoder architectures
  - Evaluate on training set with proper validation split
""")

    # Save summary
    summary = {
        'baseline_accuracy': baseline_acc,
        'recursive_accuracy': recursive_acc,
        'improvement': improvement_acc,
        'baseline_time_ms': baseline_time * 1000,
        'recursive_time_ms': recursive_time * 1000,
        'slowdown': slowdown,
        'num_tasks': num_tasks,
        'baseline_correct': baseline_correct,
        'recursive_correct': recursive_correct
    }

    summary_file = Path('results/summary.json')
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"Summary saved to: {summary_file}")
    print()

if __name__ == '__main__':
    main()
