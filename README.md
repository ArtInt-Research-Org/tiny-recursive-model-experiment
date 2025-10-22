# TRM Pure Embedding-Space Experiment

A proof-of-concept implementation of Tiny Recursive Model (TRM) architecture for pure embedding-space recursive reasoning, inspired by the TRM paper (Jolicoeur-Martineau, 2025).

## Overview

This project replicates the TRM's recursive reasoning approach using pre-trained components on macOS with MLX acceleration:

- **Embedder**: Vision encoder (Qwen3-VL-4B or MockEmbedder for testing)
- **Refiner**: Small transformer for embedding refinement
- **Decoder**: Projects embeddings back to ARC grids
- **Recursion**: 16 iterations × 6 sub-iterations per task

All operations happen in pure embedding space with a single decode at the end—faithful to the TRM architecture.

## Installation

```bash
# Clone and setup
cd tiny-recursive-model-experiment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
uv pip install --no-cache mlx mlx-lm Pillow numpy matplotlib tqdm

# Download ARC-AGI dataset
cd data
git clone https://github.com/fchollet/ARC-AGI.git
cd ..
```

## Quick Start

### Run End-to-End Test
```bash
python3 test_e2e.py
```

This tests the complete pipeline on a single task with mock embeddings.

### Run Evaluations

**Baseline (no recursion) on 50 tasks:**
```bash
python3 src/main.py --method baseline --num-tasks 50
```

**Recursive (16 steps) on 50 tasks:**
```bash
python3 src/main.py --method recursive --num-tasks 50
```

**Both methods on all 400 tasks:**
```bash
python3 src/main.py --method all --num-tasks 0
```

**With real Qwen embedder (downloads model, ~2GB):**
```bash
python3 src/main.py --method all --num-tasks 50 --no-mock
```

### Analyze Results
```bash
python3 analyze_results.py
```

## Project Structure

```
├── src/
│   ├── models/
│   │   ├── qwen_embedder.py          # Qwen3-VL vision embedder (MLX)
│   │   ├── mock_embedder.py          # Mock embedder for testing
│   │   ├── embedding_refiner.py      # Transformer refiner
│   │   ├── projection.py             # Dimension projector (2048→768)
│   │   ├── embedding_decoder.py      # Embedding-to-grid decoder
│   │   └── trm_recursive.py          # TRM recursive reasoning engine
│   ├── utils/
│   │   ├── grid_utils.py             # Grid ↔ Image conversion
│   │   ├── arc_loader.py             # ARC-AGI dataset loader
│   │   └── evaluation_embedding.py   # Evaluation framework
│   └── main.py                       # Main evaluation script
├── data/
│   └── ARC-AGI/                      # Dataset (after cloning)
├── results/
│   ├── baseline/                     # Baseline results
│   └── recursive/                    # Recursive results
├── logs/                             # Log files
├── tests/                            # Unit tests
├── test_e2e.py                       # End-to-end test
├── analyze_results.py                # Results analysis
└── project_docs/                     # Design documents
```

## Architecture

### Information Flow

```
ARC Task (train + test examples)
    ↓
[Grid → Image Conversion]
    ↓
[Qwen3-VL Embedder] → 2048-dim embeddings
    ↓
[Dimension Projector] → 768-dim embeddings (x)
    ↓
[Initialize y=0, z=0] → both 768-dim
    ↓
[Recursion Loop: 16 iterations]
  ├─ Update z: 6 sub-iterations
  │  z = refiner(concat(x, y, z))
  └─ Update y: 1 iteration
     y = refiner(concat(y, z))
    ↓
[Decoder] → Grid of colors (0-9)
```

### Key Design Decisions

1. **Pure Embedding Space**: All operations between encoding and decoding happen in embedding space—no text generation.
2. **Frozen Components**: Qwen encoder and optional refiner are frozen (no training).
3. **Dimension Matching**: Qwen outputs 2048-dim, refiner expects 768-dim → projection layer.
4. **Single Decode**: Only decode final y embedding to grid (matches TRM).

## Results

### Baseline vs Recursive (400 tasks)

| Method | Accuracy | Avg Time | Total Time |
|--------|----------|----------|-----------|
| Baseline | 0.00% | 10.4 ms | 4.2s |
| Recursive | 0.00% | 201.3 ms | 80.5s |

**Note**: 0% accuracy expected because using MockEmbedder (random embeddings). Real results with Qwen3-VL pending.

### Embedding Evolution

Embeddings successfully evolve during recursion:
- Mean norm change: 1182.7 ± 18.7
- Range: 1133 → 1250
- Confirms recursion is having an effect

## Components

### QwenEmbedder
- Loads Qwen3-VL-4B-Instruct via MLX-LM
- Extracts 2048-dim vision embeddings
- Pools multiple images to single embedding

### SimpleTransformerRefiner
- 2 transformer layers
- 768-dim hidden size
- 8 attention heads
- Transforms concatenated embeddings

### FixedSizeDecoder
- Projects 768-dim to 30×30×10 logits
- Argmax to get colors
- Crops to actual grid size

### MockEmbedder
- Generates deterministic embeddings from image hash
- Enables fast testing without model downloads
- Useful for debugging pipeline

## Testing

### Unit Tests
```bash
# Test individual components
python3 -c "from src.models.embedding_refiner import SimpleTransformerRefiner; r = SimpleTransformerRefiner(); print('✅ Refiner loads')"

python3 -c "from src.models.embedding_decoder import FixedSizeDecoder; d = FixedSizeDecoder(); print('✅ Decoder loads')"

python3 -c "from src.utils.grid_utils import grid_to_image; img = grid_to_image([[0,1],[2,3]]); print('✅ Grid conversion works')"
```

### Integration Test
```bash
python3 test_e2e.py
```

## Configuration

### Command-Line Arguments

```
--method {baseline|recursive|all}  Which method to run (default: all)
--num-tasks N                       Number of tasks (default: 50, use 0 for all)
--num-recursions N                  Recursion steps for recursive method (default: 16)
--dataset PATH                      Path to ARC dataset (default: data/ARC-AGI/data/evaluation)
--no-mock                           Use real Qwen embedder (downloads model)
```

### Hyperparameters

Edit in `src/main.py`:
- `num_recursions`: 16 (matches TRM)
- `num_sub_iterations`: 6 (TRM ratio)
- Embedding dimensions: 2048 (Qwen) → 768 (refiner)

## Known Limitations

1. **MockEmbedder**: Current results use random embeddings. Real Qwen3-VL needed for meaningful accuracy.
2. **Decoder**: Simple projection-based decoder may not be optimal for all grid sizes.
3. **No Training**: All components frozen—no fine-tuning on ARC domain.
4. **macOS Only**: Uses MLX/MLX-Metal (no CUDA support).
5. **Single Hypothesis**: Only predicts one grid per task (no ensemble/voting).

## Future Work

1. **Replace MockEmbedder**: Load real Qwen3-VL embeddings
2. **Fine-tune Refiner**: Add small trainable layers on top of frozen transformer
3. **Better Decoder**: Try positional encoding decoder or learnable projection
4. **Hyperparameter Search**: Optimize recursion depth, sub-iterations, refinement layers
5. **Ensemble Methods**: Try multiple passes with different seeds
6. **Validation Set**: Use training set for calibration
7. **Analysis**: Study which task types benefit from recursion
8. **Optimization**: Reduce slowdown factor (currently 19.3x)

## References

### Papers
- **TRM**: Jolicoeur-Martineau, A. (2025). "Less is More: Recursive Reasoning with Tiny Networks" https://arxiv.org/pdf/2510.04871
- **ARC-AGI**: Chollet, F. (2019). "On the Measure of Intelligence"
- **Self-Refine**: Madaan et al. (2023). "Self-Refine: Iterative Refinement with Self-Feedback"

### Resources
- **Qwen3-VL**: https://huggingface.co/mlx-community/Qwen3-VL-4B-Instruct-8bit
- **ARC-AGI**: https://github.com/fchollet/ARC-AGI
- **MLX**: https://github.com/ml-explore/mlx

## Troubleshooting

### "Module not found: src"
Make sure to run from project root and add to path:
```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
python3 src/main.py
```

### Memory issues
- Use MockEmbedder instead of real Qwen: `--no-mock` flag removed
- Reduce num-tasks
- Run on M1/M2+ (requires more memory than M1)

### Slow performance
- Disable logging: remove file handler from `logging.basicConfig` in `src/main.py`
- Use fewer recursion steps: `--num-recursions 8`
- Run on baseline only: `--method baseline`

## License

Research/educational use. See project_docs for design specifications.

## Contact

For questions about this implementation, refer to project_docs/ for comprehensive design documentation.

---

**Status**: Proof-of-concept complete. Pipeline validated end-to-end.
**Last Updated**: October 21, 2025
