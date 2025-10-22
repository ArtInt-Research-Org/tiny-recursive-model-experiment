# TODO: Pure Embedding-Space TRM Replication

## Timeline: 2 Weeks (Days 1-14)

---

## Week 1: Component Setup & Integration

### Day 1: Environment & Basic Setup ⚡ PRIORITY

#### Python Environment
- [ ] Install Python 3.10+: `python3 --version`
- [ ] Create venv: `python3 -m venv venv`
- [ ] Activate: `source venv/bin/activate`
- [ ] Upgrade pip: `pip install --upgrade pip`

#### Core Dependencies
- [ ] Install MLX: `pip install mlx`
- [ ] Install MLX-VLM: `pip install mlx-vlm`
- [ ] Install Pillow: `pip install Pillow`
- [ ] Install NumPy: `pip install numpy`
- [ ] Test imports:
```python
import mlx.core as mx
from mlx_vlm import load
from PIL import Image
print("✅ All imports successful")
```

#### Project Structure
- [ ] Create directories:
```bash
mkdir -p src/{models,utils} data/ARC-AGI results/{baseline,recursive} logs tests
touch src/__init__.py src/models/__init__.py src/utils/__init__.py
```

#### Download ARC-AGI
- [ ] Clone dataset: `git clone https://github.com/fchollet/ARC-AGI.git data/ARC-AGI`
- [ ] Verify: `ls data/ARC-AGI/data/evaluation/evaluation.json`
- [ ] Count tasks: Should be 400

**Estimated Time:** 1-2 hours

---

### Day 2: Qwen3-VL Embedder

#### Task 2.1: Load Qwen3-VL Model
- [ ] Create `src/models/qwen_embedder.py`
- [ ] Implement basic model loading:
```python
from mlx_vlm import load

model, processor = load("mlx-community/Qwen3-VL-4B-Instruct-8bit")
print(f"✅ Model loaded: {type(model)}")
print(f"✅ Processor loaded: {type(processor)}")
```
- [ ] Test model loads successfully
- [ ] Check memory usage (should be ~3GB)
- [ ] Time loading (should be <30s)

#### Task 2.2: Extract Vision Embeddings
- [ ] Access vision tower: `vision_encoder = model.vision_tower`
- [ ] Create test image:
```python
from PIL import Image
test_img = Image.new('RGB', (32, 32), color='red')
```
- [ ] Implement `encode_images()` method
- [ ] Test encoding single image:
```python
embedder = QwenEmbedder()
emb = embedder.encode_images([test_img])
print(f"Embedding shape: {emb.shape}")  # Should be [1, seq_len, 2048]
```
- [ ] Verify embeddings are not zeros/NaN

#### Task 2.3: Implement Pooling
- [ ] Implement `pool_to_single_vector()` (mean pooling)
- [ ] Test pooling:
```python
emb_single = embedder.pool_to_single_vector(emb)
print(f"Pooled shape: {emb_single.shape}")  # Should be [1, 2048]
```
- [ ] Test with multiple images (5-6 images for ARC task)

**Deliverable:** `src/models/qwen_embedder.py` - working embedder

**Estimated Time:** 3-4 hours

---

### Day 3: Grid Utils & Data Loading

#### Task 3.1: Grid-to-Image Conversion
- [ ] Create `src/utils/grid_utils.py`
- [ ] Define ARC color palette (10 colors, 0-9):
```python
ARC_COLORS = [
    (0, 0, 0),         # 0: black
    (0, 116, 217),     # 1: blue
    (255, 65, 54),     # 2: red
    (46, 204, 64),     # 3: green
    (255, 220, 0),     # 4: yellow
    (170, 170, 170),   # 5: grey
    (240, 18, 190),    # 6: magenta
    (255, 133, 27),    # 7: orange
    (127, 219, 255),   # 8: sky blue
    (135, 12, 37),     # 9: maroon
]
```
- [ ] Implement `grid_to_image()`:
```python
grid = [[0, 1], [2, 3]]
img = grid_to_image(grid, cell_size=32)
img.save("test_grid.png")
```
- [ ] Verify image looks correct (check colors)

#### Task 3.2: ARC Dataset Loading
- [ ] Create `src/utils/arc_loader.py`
- [ ] Implement `ARCTask` dataclass
- [ ] Implement `ARCDataset` class
- [ ] Test loading:
```python
dataset = ARCDataset("data/ARC-AGI/data/evaluation/evaluation.json")
dataset.load()
print(f"Loaded {len(dataset)} tasks")
task = dataset.get_task(list(dataset.tasks.keys())[0])
print(f"Task ID: {task.task_id}")
print(f"Train examples: {len(task.train)}")
```

**Deliverables:** 
- `src/utils/grid_utils.py`
- `src/utils/arc_loader.py`

**Estimated Time:** 2-3 hours

---

### Day 4: Refinement Network

#### Task 4.1: Simple Transformer Implementation
- [ ] Create `src/models/embedding_refiner.py`
- [ ] Implement `TransformerLayer` class:
  - [ ] Multi-head attention
  - [ ] MLP with expansion
  - [ ] Layer norms
  - [ ] Residual connections
- [ ] Implement `SimpleTransformerRefiner`:
  - [ ] 2 layers
  - [ ] 768-dim hidden size
  - [ ] 8 attention heads

#### Task 4.2: Test Refiner
- [ ] Test forward pass:
```python
refiner = SimpleTransformerRefiner(dim=768, num_layers=2)
x = mx.random.normal((1, 3, 768))  # batch, seq, dim
y = refiner(x)
print(f"Input shape: {x.shape}")
print(f"Output shape: {y.shape}")
assert y.shape == x.shape
```
- [ ] Verify output is different from input (transformation happens)
- [ ] Check it's not all zeros

#### Task 4.3: Implement Dimension Projector
- [ ] Create `src/models/projection.py`
- [ ] Implement `DimensionProjector` (2048→768)
- [ ] Test:
```python
projector = DimensionProjector(2048, 768)
x = mx.random.normal((2048,))
y = projector(x)
assert y.shape == (768,)
```

**Deliverables:**
- `src/models/embedding_refiner.py`
- `src/models/projection.py`

**Estimated Time:** 4-5 hours

---

### Day 5: Embedding Decoder

#### Task 5.1: Fixed-Size Decoder
- [ ] Create `src/models/embedding_decoder.py`
- [ ] Implement `FixedSizeDecoder` class
- [ ] Key components:
  - [ ] Projection: 768 → 30×30×10 logits
  - [ ] Reshape to grid format
  - [ ] Argmax to get colors
  - [ ] Crop to target size

#### Task 5.2: Test Decoder
- [ ] Test on various sizes:
```python
decoder = FixedSizeDecoder()

# Small grid
emb = mx.random.normal((768,))
grid = decoder.decode(emb, (3, 3))
assert len(grid) == 3
assert len(grid[0]) == 3

# Large grid
grid = decoder.decode(emb, (20, 20))
assert len(grid) == 20
assert len(grid[0]) == 20
```
- [ ] Verify all colors in valid range (0-9)
- [ ] Test edge cases (1×1, 30×30)

#### Task 5.3: Alternative Decoder (if needed)
- [ ] If fixed-size fails, implement `PositionalDecoder`
- [ ] Test with positional encodings

**Deliverable:** `src/models/embedding_decoder.py`

**Estimated Time:** 4-5 hours

---

### Weekend: Integration & Debugging

#### Task: Connect All Components
- [ ] Create `src/models/trm_recursive.py`
- [ ] Implement `TRMRecursiveReasoning` class skeleton
- [ ] Test component integration:
```python
# Load all components
embedder = QwenEmbedder()
projector = DimensionProjector()
refiner = SimpleTransformerRefiner()
decoder = FixedSizeDecoder()

# Create TRM
trm = TRMRecursiveReasoning(
    embedder, projector, refiner, decoder,
    num_recursions=1,  # Start with 1
    num_sub_iterations=1
)

# Test on single task
task = dataset.get_task(list(dataset.tasks.keys())[0])
try:
    prediction, metadata = trm.solve(task)
    print("✅ End-to-end pipeline works!")
    print(f"Prediction shape: {len(prediction)}×{len(prediction[0])}")
except Exception as e:
    print(f"❌ Error: {e}")
    # Debug and fix
```

#### Debug Dimension Mismatches
- [ ] Add dimension checking at each step
- [ ] Log shapes throughout pipeline
- [ ] Fix any mismatches found

**Estimated Time:** 3-4 hours

---

## Week 2: Recursion & Evaluation

### Day 8: Implement Full Recursion

#### Task 8.1: Complete TRM Algorithm
- [ ] Implement full `solve()` method in `TRMRecursiveReasoning`
- [ ] Key parts:
  - [ ] Encode task to x embedding
  - [ ] Initialize y=0, z=0
  - [ ] 16 recursion iterations:
    - [ ] 6 sub-iterations for z
    - [ ] 1 iteration for y
  - [ ] Track embedding norms
  - [ ] Decode only at end

#### Task 8.2: Test Recursion on Single Task
- [ ] Run with num_recursions=16
- [ ] Log embedding evolution:
```python
prediction, metadata = trm.solve(task)
print(f"z norms: {metadata['z_norms']}")
print(f"y norms: {metadata['y_norms']}")
```
- [ ] Verify:
  - [ ] Norms change over iterations (not stuck)
  - [ ] No NaN or Inf values
  - [ ] Decoder produces valid grid

#### Task 8.3: Visualize Evolution
- [ ] Create `src/utils/visualization.py`
- [ ] Plot embedding norms over iterations
- [ ] Save plots to `logs/`

**Estimated Time:** 4-5 hours

---

### Day 9: Baseline Evaluation

#### Task 9.1: Implement Baseline
- [ ] Create `src/models/baseline_embedding.py`
- [ ] Implement baseline (no recursion):
```python
def solve_baseline(task, embedder, projector, decoder):
    # Encode
    x = encode_task(task, embedder)
    x = projector(x)
    
    # Use x as y directly (no refinement)
    y = x
    
    # Decode
    grid = decoder.decode(y, target_shape)
    return grid
```

#### Task 9.2: Evaluate Baseline on Sample
- [ ] Create `src/utils/evaluation_embedding.py`
- [ ] Implement `EmbeddingEvaluator` class
- [ ] Run baseline on 10 tasks first:
```python
evaluator = EmbeddingEvaluator(dataset, embedder, refiner, decoder)
results = evaluator.evaluate_baseline(num_tasks=10)
print(f"Accuracy: {results.accuracy:.2f}%")
```
- [ ] Debug any issues

#### Task 9.3: Full Baseline Evaluation
- [ ] Run on all 400 tasks
- [ ] Expected time: ~20-30 minutes
- [ ] Save results to `results/baseline/results.json`
- [ ] Expected accuracy: 0.5-2%

**Estimated Time:** 3-4 hours

---

### Day 10: Recursive Evaluation (Sample)

#### Task 10.1: Test on 10 Tasks
- [ ] Run recursive method on 10 tasks
- [ ] Compare to baseline on same 10:
```python
baseline_results = evaluate_baseline(num_tasks=10)
recursive_results = evaluate_recursive(num_tasks=10)

print(f"Baseline: {baseline_results.accuracy:.2f}%")
print(f"Recursive: {recursive_results.accuracy:.2f}%")
print(f"Improvement: {recursive_results.accuracy - baseline_results.accuracy:+.2f}%")
```
- [ ] Analyze embedding evolution for correct vs incorrect

#### Task 10.2: Debug & Optimize
- [ ] If accuracy is 0%, debug:
  - [ ] Check decoder is working
  - [ ] Verify embeddings evolve
  - [ ] Try different projection strategies
- [ ] If too slow, optimize:
  - [ ] Profile bottlenecks
  - [ ] Reduce recursions for testing (8 instead of 16)

#### Task 10.3: Expand to 50 Tasks
- [ ] Once working, run on 50 tasks
- [ ] Expected time: ~1 hour
- [ ] Save results

**Estimated Time:** 5-6 hours

---

### Day 11: Full Recursive Evaluation

#### Task 11.1: Run Full Evaluation
- [ ] Run recursive on all 400 tasks
- [ ] Expected time: 3-4 hours (let it run)
- [ ] Monitor progress:
```python
for i, (task, result) in enumerate(zip(tasks, results)):
    if i % 50 == 0:
        current_acc = sum(r.correct for r in results[:i]) / i * 100
        print(f"{i}/400: Current accuracy: {current_acc:.2f}%")
```
- [ ] Save results to `results/recursive/results.json`

#### Task 11.2: Initial Analysis (while running)
- [ ] Watch embedding evolution patterns
- [ ] Identify tasks where recursion helps
- [ ] Note common failure modes

**Estimated Time:** 4-5 hours (mostly wait time)

---

### Day 12: Results Analysis

#### Task 12.1: Load and Compare Results
- [ ] Load both result files
- [ ] Create comparison table:
```python
import pandas as pd

comparison = pd.DataFrame({
    'Method': ['Baseline', 'Recursive (16 steps)'],
    'Accuracy': [baseline_acc, recursive_acc],
    'Improvement': [0, recursive_acc - baseline_acc],
    'Avg Time': [baseline_time, recursive_time]
})
print(comparison)
```

#### Task 12.2: Statistical Analysis
- [ ] Calculate significance (if applicable)
- [ ] Analyze by grid size
- [ ] Analyze by recursion step (when did it get correct?)

#### Task 12.3: Visualizations
- [ ] Create accuracy comparison plot
- [ ] Plot embedding norm evolution for successful tasks
- [ ] Plot embedding norm evolution for failed tasks
- [ ] Compare patterns

**Estimated Time:** 4-5 hours

---

### Day 13: Deep Analysis & Documentation

#### Task 13.1: Task Category Analysis
- [ ] Group tasks by characteristics:
  - [ ] Small grids (≤10×10) vs large (>10×10)
  - [ ] Simple patterns vs complex
  - [ ] Color transformations vs spatial
- [ ] Measure accuracy per category
- [ ] Identify where recursion helps most

#### Task 13.2: Embedding Evolution Analysis
- [ ] Analyze embedding statistics:
  - [ ] How much do norms change?
  - [ ] Do they converge or keep changing?
  - [ ] Correlation with correctness
- [ ] Visualize embedding trajectories (PCA/t-SNE if useful)

#### Task 13.3: Create Results Document
- [ ] Write `RESULTS.md`:
  - [ ] Executive summary
  - [ ] Baseline vs recursive comparison
  - [ ] Key findings
  - [ ] Limitations
  - [ ] Future work

**Estimated Time:** 5-6 hours

---

### Day 14: Cleanup & Final Documentation

#### Task 14.1: Code Cleanup
- [ ] Add comprehensive docstrings
- [ ] Add type hints everywhere
- [ ] Remove debug print statements
- [ ] Format code consistently
- [ ] Add error handling

#### Task 14.2: Write Tests
- [ ] Create `tests/test_embedder.py`
- [ ] Create `tests/test_refiner.py`
- [ ] Create `tests/test_decoder.py`
- [ ] Create `tests/test_integration.py`
- [ ] Run all tests: `python -m pytest tests/`

#### Task 14.3: Documentation
- [ ] Update README.md:
  - [ ] Project overview
  - [ ] Installation instructions
  - [ ] Usage examples
  - [ ] Results summary
  - [ ] Limitations
- [ ] Create requirements.txt with versions:
```
mlx>=0.20.0
mlx-vlm>=0.1.0
Pillow>=10.0.0
numpy>=1.24.0
matplotlib>=3.7.0  # for visualization
```
- [ ] Document architecture decisions

#### Task 14.4: Final Verification
- [ ] Test installation on fresh environment
- [ ] Run single task end-to-end
- [ ] Verify all deliverables present

**Estimated Time:** 5-6 hours

---

## Quick Reference Commands

### Daily Workflow
```bash
# Activate environment
cd trm-pure-embedding
source venv/bin/activate
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"

# Run single task test
python -c "
from src.models.trm_recursive import TRMRecursiveReasoning
from src.models.qwen_embedder import QwenEmbedder
from src.models.embedding_refiner import SimpleTransformerRefiner
from src.models.embedding_decoder import FixedSizeDecoder
from src.models.projection import DimensionProjector
from src.utils.arc_loader import ARCDataset

# Load components
embedder = QwenEmbedder()
projector = DimensionProjector()
refiner = SimpleTransformerRefiner()
decoder = FixedSizeDecoder()

# Create TRM
trm = TRMRecursiveReasoning(embedder, projector, refiner, decoder)

# Load task
dataset = ARCDataset('data/ARC-AGI/data/evaluation/evaluation.json')
dataset.load()
task = list(dataset)[0]

# Solve
prediction, metadata = trm.solve(task)
print(f'Prediction: {prediction}')
print(f'Embedding norms: {metadata[\"y_norms\"]}')
"

# Run baseline evaluation (10 tasks)
python src/main.py --method baseline --num-tasks 10

# Run recursive evaluation (10 tasks)
python src/main.py --method recursive --num-tasks 10

# Full evaluation
python src/main.py --method all
```

### Debug Commands
```python
# Check embedding shapes
print(f"x shape: {x.shape}")  # Should be [768]
print(f"y shape: {y.shape}")  # Should be [768]
print(f"z shape: {z.shape}")  # Should be [768]

# Check norms
print(f"x norm: {float(mx.linalg.norm(x)):.4f}")
print(f"y norm: {float(mx.linalg.norm(y)):.4f}")
print(f"z norm: {float(mx.linalg.norm(z)):.4f}")

# Check for NaN/Inf
print(f"x has NaN: {mx.any(mx.isnan(x))}")
print(f"y has Inf: {mx.any(mx.isinf(y))}")
```

### Memory Monitoring
```bash
# Monitor memory during run
watch -n 1 "ps aux | grep python | grep -v grep | awk '{print \$6/1024\" MB\"}'"

# Or in Python
import psutil
import os
process = psutil.Process(os.getpid())
print(f"Memory: {process.memory_info().rss / 1024 / 1024:.2f} MB")
```

---

## Troubleshooting Guide

### Issue: Embeddings are all zeros
**Solution:**
- Check model loaded correctly
- Verify images are not empty
- Test with known good image

### Issue: Decoder produces invalid grids
**Solution:**
- Check projection dimensions match
- Verify logits are reasonable (not all same value)
- Try simpler decoder (e.g., random for testing)

### Issue: Recursion doesn't change embeddings
**Solution:**
- Verify refiner is being called
- Check refiner isn't identity function
- Add logging to track changes

### Issue: Out of memory
**Solution:**
- Clear cache: `mx.metal.clear_cache()`
- Process one task at a time
- Reduce recursion steps temporarily

### Issue: Too slow
**Solution:**
- Profile code to find bottleneck
- Check if running on CPU instead of GPU
- Reduce number of recursions for testing

---

## Success Criteria Checklist

### Week 1 (Setup)
- [ ] All components load successfully
- [ ] Single task runs end-to-end
- [ ] Embeddings are extracted correctly
- [ ] Recursion loop executes without errors

### Week 2 (Evaluation)
- [ ] Baseline evaluation completes
- [ ] Recursive evaluation completes
- [ ] Achieve >0.25% accuracy (better than random)
- [ ] Embeddings evolve across recursions

### Stretch Goals
- [ ] Achieve 1-3% accuracy
- [ ] Clear difference between baseline and recursive
- [ ] Identify task patterns that benefit
- [ ] Complete documentation

---

## Document Metadata

**Created:** October 21, 2025  
**Approach:** Pure embedding-space TRM replication  
**Timeline:** 14 days  
**Platform:** M4 MacBook Air  
**Status:** Ready to Execute

**Expected Outcomes:**
- Proof-of-concept: Pure embedding recursion works
- Accuracy: 0.5-3% (realistic for zero-shot)
- Insights: When/how recursion helps in embedding space
- Code: Clean, documented, reproducible

**Start Date:** ___________  
**Completion Date:** ___________