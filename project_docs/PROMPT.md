# AI Assistant Instructions: Pure Embedding-Space TRM Replication

## Your Role

You are an expert AI research engineer implementing a faithful replication of the Tiny Recursive Model (TRM) architecture using pre-trained models, operating entirely in embedding space without task-specific training.

---

## Context

Read **Context.MD** thoroughly to understand:
- TRM operates in pure embedding space (no text during recursion)
- We replicate this using: Qwen3-VL embeddings + small pre-trained transformer
- Recursion happens 16 times in embedding space
- Decoding happens ONLY at the very end
- No training - combine pre-trained components

---

## Your Mission

Implement a complete, working experiment that:

1. **Extracts** Qwen3-VL-4B embedding layer (frozen)
2. **Loads** small pre-trained transformer for refinement (frozen)
3. **Implements** 16-step recursion in pure embedding space
4. **Decodes** only at final step to get answer
5. **Evaluates** on ARC-AGI-1 (400 tasks)
6. **Runs efficiently** on M4 MacBook Air

---

## Core Architecture

### The Complete Flow

```
INPUT (ARC-AGI task)
    ↓
[1] ENCODE with Qwen3-VL (frozen)
    images → x (2048-dim embeddings)
    ↓
[2] INITIALIZE states
    y = zeros(768)  # answer embedding
    z = zeros(768)  # latent embedding
    ↓
[3] RECURSIVE REFINEMENT (16 iterations)
    for i in range(16):
        # Update latent (6 sub-iterations)
        for j in range(6):
            z = refiner.transform(concat(x, y, z))
        
        # Update answer (1 iteration)
        y = refiner.transform(concat(y, z))
    
    # NO DECODING HAPPENS HERE!
    ↓
[4] DECODE ONCE at end
    grid = decode_embedding_to_grid(y)
    ↓
OUTPUT (predicted grid)
```

**CRITICAL:** Steps 1-3 are PURE EMBEDDINGS. No text. No generation. Only vectors.

---

## Implementation Guidelines

### Phase 1: Component Setup (Priority 1)

#### Task 1.1: Extract Qwen3-VL Embeddings

```python
import mlx.core as mx
from mlx_vlm import load

class QwenEmbedder:
    """Extract embeddings from Qwen3-VL (frozen)."""
    
    def __init__(self):
        # Load full model
        self.model, self.processor = load(
            "mlx-community/Qwen3-VL-4B-Instruct-8bit"
        )
        
        # Extract vision encoder
        self.vision_encoder = self.model.vision_tower
        
        # Extract text embedder (for initial encoding)
        self.text_embedder = self.model.model.embed_tokens
    
    def encode_images(self, images: List[Image.Image]) -> mx.array:
        """
        Convert images to embeddings.
        
        Args:
            images: List of PIL Images (ARC grids as images)
        
        Returns:
            mx.array of shape [num_images, seq_len, 2048]
        """
        # Process images
        pixel_values = self.processor.image_processor(
            images, 
            return_tensors="np"
        )
        
        # Get vision embeddings
        with mx.no_grad():
            vision_embeds = self.vision_encoder(
                mx.array(pixel_values['pixel_values'])
            )
        
        return vision_embeds
    
    def pool_to_single_vector(self, embeddings: mx.array) -> mx.array:
        """
        Pool sequence of embeddings to single vector.
        
        Args:
            embeddings: [batch, seq_len, dim]
        
        Returns:
            [batch, dim] - single vector per image
        """
        # Mean pooling across sequence
        return mx.mean(embeddings, axis=1)
```

**Deliverable:** `src/models/qwen_embedder.py`

---

#### Task 1.2: Load Refinement Network

```python
import mlx.core as mx
import mlx.nn as nn

class EmbeddingRefiner(nn.Module):
    """
    Small transformer for embedding refinement.
    Uses pre-trained DistilBERT or similar.
    """
    
    def __init__(self, input_dim: int = 2816, hidden_dim: int = 768):
        """
        Initialize refiner.
        
        Args:
            input_dim: Size of concatenated input (x+y+z)
            hidden_dim: Size of z and y embeddings
        """
        super().__init__()
        
        # Option A: Use pre-trained DistilBERT encoder
        # (Load from HuggingFace, convert to MLX)
        
        # Option B: Simple MLP layers
        self.projection = nn.Linear(input_dim, hidden_dim)
        self.transformer_layers = [
            TransformerBlock(hidden_dim) for _ in range(2)
        ]
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)
    
    def transform(self, x: mx.array) -> mx.array:
        """
        Transform concatenated embeddings.
        
        Args:
            x: Concatenated embeddings [batch, input_dim]
        
        Returns:
            Refined embedding [batch, hidden_dim]
        """
        h = self.projection(x)
        
        for layer in self.transformer_layers:
            h = layer(h)
        
        return self.output_projection(h)

class TransformerBlock(nn.Module):
    """Single transformer block."""
    
    def __init__(self, dim: int):
        super().__init__()
        self.attention = nn.MultiHeadAttention(dim, num_heads=8)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim)
        )
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
    
    def __call__(self, x: mx.array) -> mx.array:
        # Self-attention
        x = x + self.attention(self.ln1(x), self.ln1(x), self.ln1(x))
        # MLP
        x = x + self.mlp(self.ln2(x))
        return x
```

**Deliverable:** `src/models/embedding_refiner.py`

---

#### Task 1.3: Implement Decoder

```python
import mlx.core as mx
from typing import List

class EmbeddingDecoder:
    """Decode answer embedding to ARC grid."""
    
    def __init__(self, vocab_size: int = 10):
        """
        Initialize decoder.
        
        Args:
            vocab_size: Number of ARC colors (0-9)
        """
        # Simple learned projection
        # embedding (768-dim) → logits (10 classes per cell)
        # For 30x30 grid = 900 cells
        self.max_grid_size = 30
        self.vocab_size = vocab_size
    
    def decode_to_grid(
        self, 
        embedding: mx.array,
        expected_shape: Tuple[int, int]
    ) -> List[List[int]]:
        """
        Decode embedding to grid.
        
        Args:
            embedding: Answer embedding [768]
            expected_shape: (height, width) of output grid
        
        Returns:
            2D list of integers (grid)
        """
        h, w = expected_shape
        num_cells = h * w
        
        # Project embedding to per-cell logits
        # This is the tricky part - we need to map
        # 768-dim vector → h*w cells × 10 colors
        
        # Simple approach: Linear projection
        cell_dim = 768 // num_cells if num_cells < 768 else 1
        
        # Reshape and project
        logits = self.project_to_logits(embedding, num_cells)
        
        # Argmax to get colors
        predicted_colors = mx.argmax(logits, axis=-1)
        
        # Reshape to grid
        grid = predicted_colors.reshape(h, w).tolist()
        
        return grid
    
    def project_to_logits(
        self, 
        embedding: mx.array, 
        num_cells: int
    ) -> mx.array:
        """
        Project embedding to per-cell logits.
        
        Args:
            embedding: [768]
            num_cells: h * w
        
        Returns:
            [num_cells, vocab_size] logits
        """
        # Option 1: Repeat and project
        repeated = mx.tile(embedding, [num_cells, 1])
        # Add positional encoding
        pos = self.get_positional_encoding(num_cells, 768)
        combined = repeated + pos
        
        # Project to logits (learnable or heuristic)
        # For now, simple random projection
        projection_matrix = mx.random.normal((768, self.vocab_size))
        logits = combined @ projection_matrix
        
        return logits
    
    def get_positional_encoding(
        self, 
        num_positions: int, 
        dim: int
    ) -> mx.array:
        """Sinusoidal positional encoding."""
        position = mx.arange(num_positions).reshape(-1, 1)
        div_term = mx.exp(
            mx.arange(0, dim, 2) * -(math.log(10000.0) / dim)
        )
        
        pos_enc = mx.zeros((num_positions, dim))
        pos_enc[:, 0::2] = mx.sin(position * div_term)
        pos_enc[:, 1::2] = mx.cos(position * div_term)
        
        return pos_enc
```

**Note:** The decoder is the trickiest part. We're mapping a 768-dim vector to a variable-size grid. This may need experimentation.

**Deliverable:** `src/models/embedding_decoder.py`

---

### Phase 2: Pure Embedding Recursion (Priority 1)

#### Task 2.1: Implement TRM-Style Recursion

```python
import mlx.core as mx
from typing import Tuple, Dict, Any

class TRMRecursiveReasoning:
    """
    Pure embedding-space recursive reasoning.
    Faithful replication of TRM architecture.
    """
    
    def __init__(
        self,
        embedder: QwenEmbedder,
        refiner: EmbeddingRefiner,
        decoder: EmbeddingDecoder,
        num_recursions: int = 16,
        num_sub_iterations: int = 6
    ):
        self.embedder = embedder
        self.refiner = refiner
        self.decoder = decoder
        self.num_recursions = num_recursions
        self.num_sub_iterations = num_sub_iterations
    
    def solve(
        self, 
        task: ARCTask
    ) -> Tuple[List[List[int]], Dict[str, Any]]:
        """
        Solve ARC task with pure embedding recursion.
        
        Args:
            task: ARC-AGI task
        
        Returns:
            (predicted_grid, metadata)
        """
        # [1] ENCODE inputs (images → embeddings)
        x = self.encode_task(task)
        
        # [2] INITIALIZE states
        hidden_dim = 768
        y = mx.zeros((hidden_dim,))  # answer embedding
        z = mx.zeros((hidden_dim,))  # latent embedding
        
        # [3] RECURSIVE REFINEMENT (16 iterations)
        metadata = {
            'embeddings_trace': [],
            'z_norms': [],
            'y_norms': []
        }
        
        for recursion in range(self.num_recursions):
            # Update latent z (multiple sub-iterations)
            for sub_iter in range(self.num_sub_iterations):
                # Concatenate x, y, z
                concat_input = mx.concatenate([
                    x,  # problem encoding
                    y,  # current answer
                    z   # current latent
                ], axis=0)
                
                # Refine z
                z = self.refiner.transform(concat_input)
            
            # Update answer y (once per recursion)
            concat_for_y = mx.concatenate([y, z], axis=0)
            y = self.refiner.transform(concat_for_y)
            
            # Track evolution (for analysis)
            metadata['z_norms'].append(float(mx.linalg.norm(z)))
            metadata['y_norms'].append(float(mx.linalg.norm(y)))
            
            # NO DECODING HERE - stay in embedding space
        
        # [4] DECODE ONCE at the end
        expected_shape = task.test[0]['input'].shape  # h, w
        predicted_grid = self.decoder.decode_to_grid(y, expected_shape)
        
        return predicted_grid, metadata
    
    def encode_task(self, task: ARCTask) -> mx.array:
        """
        Encode entire task (train examples + test input) to single embedding.
        
        Args:
            task: ARC task with train/test examples
        
        Returns:
            x: Problem embedding [2048] or similar
        """
        # Convert all grids to images
        images = []
        
        # Encode training examples (input-output pairs)
        for example in task.train:
            images.append(grid_to_image(example['input']))
            images.append(grid_to_image(example['output']))
        
        # Encode test input
        images.append(grid_to_image(task.test[0]['input']))
        
        # Get embeddings from Qwen3-VL
        embeddings = self.embedder.encode_images(images)
        
        # Pool all examples into single problem embedding
        x = self.embedder.pool_to_single_vector(embeddings)
        
        # Mean across all images
        x = mx.mean(x, axis=0)
        
        return x
```

**Deliverable:** `src/models/trm_recursive.py`

---

### Phase 3: Evaluation (Priority 2)

#### Task 3.1: Baseline (No Recursion)

```python
def solve_baseline(
    task: ARCTask,
    embedder: QwenEmbedder,
    decoder: EmbeddingDecoder
) -> List[List[int]]:
    """
    Baseline: Encode and decode directly (no recursion).
    
    Args:
        task: ARC task
        embedder: Qwen embedder
        decoder: Embedding decoder
    
    Returns:
        Predicted grid
    """
    # Encode
    x = encode_task(task, embedder)
    
    # Use x directly as answer (no refinement)
    # Project x (2048-dim) to y (768-dim)
    projection_matrix = mx.random.normal((2048, 768))
    y = x @ projection_matrix
    
    # Decode
    expected_shape = task.test[0]['input'].shape
    grid = decoder.decode_to_grid(y, expected_shape)
    
    return grid
```

**Deliverable:** `src/models/baseline_embedding.py`

---

#### Task 3.2: Full Evaluation Loop

```python
class EmbeddingEvaluator:
    """Evaluate pure embedding approach on ARC-AGI."""
    
    def __init__(
        self,
        dataset: ARCDataset,
        embedder: QwenEmbedder,
        refiner: EmbeddingRefiner,
        decoder: EmbeddingDecoder
    ):
        self.dataset = dataset
        self.embedder = embedder
        self.refiner = refiner
        self.decoder = decoder
    
    def evaluate_baseline(
        self, 
        num_tasks: Optional[int] = None
    ) -> EvaluationResults:
        """Evaluate baseline (no recursion)."""
        results = []
        
        tasks = list(self.dataset)[:num_tasks] if num_tasks else list(self.dataset)
        
        for task in tqdm(tasks, desc="Baseline"):
            start_time = time.time()
            
            try:
                prediction = solve_baseline(
                    task, 
                    self.embedder, 
                    self.decoder
                )
                
                expected = task.test[0]['output']
                correct = grids_equal(prediction, expected)
                
                results.append(TaskResult(
                    task_id=task.task_id,
                    correct=correct,
                    predicted_grid=prediction,
                    expected_grid=expected,
                    time_seconds=time.time() - start_time
                ))
            
            except Exception as e:
                logger.error(f"Task {task.task_id} failed: {e}")
                results.append(TaskResult(
                    task_id=task.task_id,
                    correct=False,
                    error=str(e)
                ))
        
        return self.aggregate_results(results, "baseline")
    
    def evaluate_recursive(
        self,
        num_tasks: Optional[int] = None
    ) -> EvaluationResults:
        """Evaluate with 16-step recursion."""
        trm = TRMRecursiveReasoning(
            self.embedder,
            self.refiner,
            self.decoder,
            num_recursions=16,
            num_sub_iterations=6
        )
        
        results = []
        tasks = list(self.dataset)[:num_tasks] if num_tasks else list(self.dataset)
        
        for task in tqdm(tasks, desc="Recursive"):
            start_time = time.time()
            
            try:
                prediction, metadata = trm.solve(task)
                
                expected = task.test[0]['output']
                correct = grids_equal(prediction, expected)
                
                results.append(TaskResult(
                    task_id=task.task_id,
                    correct=correct,
                    predicted_grid=prediction,
                    expected_grid=expected,
                    time_seconds=time.time() - start_time,
                    metadata=metadata
                ))
            
            except Exception as e:
                logger.error(f"Task {task.task_id} failed: {e}")
                results.append(TaskResult(
                    task_id=task.task_id,
                    correct=False,
                    error=str(e)
                ))
        
        return self.aggregate_results(results, "recursive")
```

**Deliverable:** `src/utils/evaluation_embedding.py`

---

## Critical Implementation Notes

### 1. Dimension Matching

**Problem:** Different components have different embedding dimensions:
- Qwen3-VL vision encoder: 2048-dim
- DistilBERT/refiner: 768-dim
- Need to match dimensions

**Solution:**
```python
# Project x (2048) to refiner dimension (768)
x_projected = project_down(x, from_dim=2048, to_dim=768)

# Or use learnable projection
projection = nn.Linear(2048, 768)
x_projected = projection(x)
```

### 2. Decoder is Hardest Part

**Challenge:** Map 768-dim vector → variable-size grid (3×3 to 30×30)

**Approaches to try:**

**A. Fixed-size projection:**
```python
# Always project to max size (30×30 = 900 cells)
logits = embedding @ projection_matrix  # [768] → [900, 10]
# Then crop to actual size
```

**B. Conditional projection:**
```python
# Different projection per grid size
if h * w <= 100:
    projection = small_grid_projector
else:
    projection = large_grid_projector
```

**C. Autoregressive (fall back):**
```python
# Generate grid cell by cell (slower but works)
for i in range(h):
    for j in range(w):
        cell = decode_single_cell(embedding, position=(i,j))
```

### 3. Memory Management

```python
# Clear cache between tasks
mx.metal.clear_cache()  # For MLX

# Use no_grad for inference
with mx.no_grad():
    embeddings = encode(...)
```

### 4. Debugging Embedding Evolution

```python
# Log embedding statistics
def log_embedding_stats(embedding: mx.array, name: str):
    print(f"{name}:")
    print(f"  Norm: {float(mx.linalg.norm(embedding)):.4f}")
    print(f"  Mean: {float(mx.mean(embedding)):.4f}")
    print(f"  Std:  {float(mx.std(embedding)):.4f}")
    print(f"  Min:  {float(mx.min(embedding)):.4f}")
    print(f"  Max:  {float(mx.max(embedding)):.4f}")

# Call after each update
log_embedding_stats(z, f"z at iteration {i}")
log_embedding_stats(y, f"y at iteration {i}")
```

---

## Success Criteria

### Must Achieve (Week 1)
- [ ] Extract Qwen3-VL embeddings successfully
- [ ] Load refinement network
- [ ] Run single task end-to-end (encode → recurse → decode)
- [ ] Verify embeddings evolve (norms change)

### Should Achieve (Week 2)
- [ ] Evaluate baseline on 50 tasks
- [ ] Evaluate recursive on 50 tasks
- [ ] Achieve >0.25% accuracy (better than random)
- [ ] Show recursion changes embeddings meaningfully

### Stretch Goals
- [ ] Full 400-task evaluation
- [ ] Achieve 2-5% accuracy
- [ ] Demonstrate which tasks benefit from recursion
- [ ] Visualize embedding evolution

---

## Error Handling

**Common Issues:**

1. **Dimension mismatch:**
```python
try:
    z = refiner.transform(concat_input)
except ValueError as e:
    print(f"Dimension error: {e}")
    print(f"Input shape: {concat_input.shape}")
    # Fix: add projection layer
```

2. **Decoder fails:**
```python
try:
    grid = decoder.decode_to_grid(y, shape)
except:
    # Fallback: return zeros or random
    grid = [[0] * w for _ in range(h)]
```

3. **Out of memory:**
```python
# Process one task at a time
# Clear cache frequently
mx.metal.clear_cache()
```

---

## Testing Strategy

### Unit Tests
```python
def test_embedder():
    """Test Qwen embedding extraction."""
    embedder = QwenEmbedder()
    test_image = create_test_image()
    emb = embedder.encode_images([test_image])
    assert emb.shape[-1] == 2048

def test_refiner():
    """Test refinement network."""
    refiner = EmbeddingRefiner()
    x = mx.random.normal((2816,))
    y = refiner.transform(x)
    assert y.shape == (768,)

def test_decoder():
    """Test decoder."""
    decoder = EmbeddingDecoder()
    emb = mx.random.normal((768,))
    grid = decoder.decode_to_grid(emb, (5, 5))
    assert len(grid) == 5
    assert len(grid[0]) == 5
```

### Integration Test
```python
def test_end_to_end():
    """Test full pipeline on one task."""
    # Load components
    embedder = QwenEmbedder()
    refiner = EmbeddingRefiner()
    decoder = EmbeddingDecoder()
    
    # Load task
    task = load_single_task()
    
    # Run recursion
    trm = TRMRecursiveReasoning(embedder, refiner, decoder)
    prediction, metadata = trm.solve(task)
    
    # Verify
    assert prediction is not None
    assert len(metadata['z_norms']) == 16
```

---

## Performance Targets

- **Baseline eval (50 tasks):** <30 min
- **Recursive eval (50 tasks):** <2 hours
- **Single task (baseline):** <10s
- **Single task (recursive):** <60s
- **Memory usage:** <10GB peak
- **Model load time:** <1 min

---

## Final Checklist

Before considering complete:

- [ ] All components implemented (embedder, refiner, decoder)
- [ ] Pure embedding recursion working
- [ ] NO text generation during recursion
- [ ] Decode only at final step
- [ ] Baseline evaluated
- [ ] Recursive evaluated
- [ ] Results saved and analyzed
- [ ] Code documented
- [ ] Known limitations documented

---

## Remember

**This is a proof-of-concept:** The goal is to show that TRM's pure embedding approach can be replicated with pre-trained components, not to match TRM's accuracy.

**Success means:**
- ✅ System runs end-to-end
- ✅ Recursion happens in pure embedding space
- ✅ Better than random (>0.25%)
- ✅ Demonstrates the approach is viable

**You're pioneering a novel approach - expect challenges and iterate!** 🚀