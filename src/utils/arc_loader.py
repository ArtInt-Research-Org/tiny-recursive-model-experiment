"""
ARC-AGI dataset loader and task representation.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class ARCTask:
    """Representation of a single ARC-AGI task."""
    task_id: str
    train: List[Dict[str, List[List[int]]]]  # List of {input, output} dicts
    test: List[Dict[str, List[List[int]]]]   # List of {input, (output if avail)} dicts

    def __post_init__(self):
        """Validate task structure."""
        if not self.train:
            raise ValueError(f"Task {self.task_id} has no training examples")
        if not self.test:
            raise ValueError(f"Task {self.task_id} has no test examples")

        # Each training example should have input and output
        for i, example in enumerate(self.train):
            if 'input' not in example or 'output' not in example:
                raise ValueError(
                    f"Task {self.task_id} train[{i}] missing input or output"
                )

        # Test example must have input
        if 'input' not in self.test[0]:
            raise ValueError(f"Task {self.task_id} test[0] missing input")


class ARCDataset:
    """Load and manage ARC-AGI dataset."""

    def __init__(self, dataset_path: str):
        """
        Initialize dataset loader.

        Args:
            dataset_path: Path to evaluation.json or training.json
        """
        self.dataset_path = Path(dataset_path)
        self.tasks: Dict[str, ARCTask] = {}

    def load(self) -> None:
        """Load all tasks from JSON file."""
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.dataset_path}")

        with open(self.dataset_path, 'r') as f:
            data = json.load(f)

        self.tasks = {}
        for task_id, task_data in data.items():
            try:
                task = ARCTask(
                    task_id=task_id,
                    train=task_data.get('train', []),
                    test=task_data.get('test', [])
                )
                self.tasks[task_id] = task
            except ValueError as e:
                print(f"Warning: Failed to load task {task_id}: {e}")

        print(f"✅ Loaded {len(self.tasks)} tasks from {self.dataset_path.name}")

    def get_task(self, task_id: str) -> Optional[ARCTask]:
        """Get task by ID."""
        return self.tasks.get(task_id)

    def __len__(self) -> int:
        """Get number of tasks."""
        return len(self.tasks)

    def __iter__(self):
        """Iterate over tasks."""
        return iter(self.tasks.values())

    def get_all_task_ids(self) -> List[str]:
        """Get all task IDs."""
        return list(self.tasks.keys())
