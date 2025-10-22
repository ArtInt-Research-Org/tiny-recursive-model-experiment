# Technical Design Document: Pure Embedding-Space TRM Replication

## System Architecture

### High-Level Overview

```
┌──────────────────────────────────────────────────────────────┐
│                    M4 MacBook Air                             │
│  ┌────────────────────────────────────────────────────────┐  │
│  │              ARC-AGI Task Input                        │  │
│  │         (JSON with train/test grids)                   │  │
│  └────────────────┬───────────────────────────────────────┘  │
│                   │                                           │
│  ┌────────────────▼───────────────────────────────────────┐  │
│  │         Grid-to-Image Converter                        │  │
│  │  (Convert integer grids to RGB images)                 │  │
│  └────────────────┬───────────────────────────────────────┘  │
│                   │                                           │
│  ┌────────────────▼───────────────────────────────────────┐  │
│  │         Qwen3-VL Embedder (Frozen)                     │  │
│  │  Vision Tower: Images → 2048-dim embeddings            │  │
│  └────────────────┬───────────────────────────────────────┘  │
│                   │                                           │
│              [x: 2048-dim]                                    │
│                   │                                           │
│  ┌────────────────▼───────────────────────────────────────┐  │
│  │        Dimension Projection                            │  │
│  │  2048-dim → 768-dim (match refiner)                    │  │
│  └────────────────┬───────────────────────────────────────┘  │
│                   │                                           │
│         [x: 768-dim] + [y: 768-dim] + [z: 768-dim]          │
│                   │                                           │
│  ┌────────────────▼───────────────────────────────────────┐  │
│  │   ╔═══════════════════════════════════════════╗        │  │
│  │   ║  Pure Embedding Recursion (16 iterations)║        │  │
│  │   ║                                           ║        │  │
│  │   ║  for i in range(16):                     ║        │  │
│  │   ║      # Update latent z (6 sub-steps)     ║        │  │
│  │   ║      for j in range(6):                  ║        │  │
│  │   ║          z = refiner(x, y, z)            ║        │  │
│  │   ║                                           ║        │  │
│  │   ║      # Update answer y (1 step)          ║        │  │
│  │   ║      y = refiner(y, z)                   ║        │  │
│  │   ║                                           ║        │  │
│  │   ║  (NO text generation, NO decoding)       ║        │  │
│  │   ╚═══════════════════════════════════════════╝        │  │
│  │                  Refinement Network                     │  │
│  │            (DistilBERT or similar, Frozen)              │  │
│  └────────────────┬───────────────────────────────────────┘  │
│                   │                                           │
│              [y: 768-dim final]                               │
│                   │                                           │
│  ┌────────────────▼───────────────────────────────────────┐  │
│  │         Embedding Decoder                              │  │
│  │  768-dim vector → h×w grid (0-9 colors)                │  │
│  └────────────────┬───────────────────────────────────────┘  │
│                   │                                           │
│  ┌────────────────▼───────────────────────────────────────┐  │
│  │         Predicted Grid Output                          │  │
│  │  [[0,1,2], [3,4,5], ...]                               │  │
│  └────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
```

---

## Component Design

### 1. Qwen3-VL Embedder (Frozen)

**File:** `src/models/qwen_embedder.py`

**Purpose:** Extract vision embeddings from ARC grid images

**Architecture:**
```python
class QwenEmbedder:
    """
    Frozen Qwen3-VL vision encoder.
    Converts images to dense embeddings.
    """
    
    Components:
    ├── model: Full Qwen3-VL-4B model
    ├── processor: Image preprocessing
    ├── vision_tower: SigLIP-style vision encoder
    └── projection: Optional 2048→768 projection
    
    Input:  List[PIL.Image]
    Output: mx.array (shape: [batch, 2048] or [batch, 768])
```

**Key Operations:**

```python
def encode_images(self, images: List[Image.Image]) -> mx.array:
    """
    Encode images to embeddings.
    
    Flow:
    1. Preprocess images (resize to 896×896)
    2. Pass through vision tower
    3. Get last hidden state
    4. Mean pool across spatial dimensions
    5. Return [batch, 2048] embeddings
    """
    
def pool_to_task_embedding(self, image_embeddings: mx.array) -> mx.array:
    """
    Pool multiple image embeddings to single task embedding.
    
    Input:  [num_images, 2048]  (train pairs + test input)
    Output: [2048]               (single problem representation)
    
    Strategy: Mean pooling across all images
    """
```

**MLX Implementation Details:**
```python
# Load model
from mlx_vlm import load

model, processor = load("mlx-community/Qwen3-VL-4B-Instruct-8bit")

# Extract vision tower (frozen)
vision_encoder = model.vision_tower

# Freeze weights
for param in vision_encoder.parameters():
    param.requires_grad = False

# Forward pass
with mx.no_grad():
    pixel_values = processor.image_processor(images)
    embeddings = vision_encoder(mx.array(pixel_values))
```

---

### 2. Embedding Refiner (Frozen)

**File:** `src/models/embedding_refiner.py`

**Purpose:** Transform embeddings recursively (like TRM's network)

**Architecture Options:**

#### Option A: Pre-trained DistilBERT Encoder

```python
class DistilBERTRefiner:
    """
    Use DistilBERT's encoder layers for refinement.
    
    Pros:
    - Already trained on diverse data
    - Good at embedding transformations
    - ~60M parameters (lightweight)
    
    Cons:
    - Designed for text, not task embeddings
    - May not transfer well
    """
    
    def __init__(self):
        # Load pre-trained DistilBERT
        from transformers import DistilBertModel
        self.encoder = DistilBertModel.from_pretrained('distilbert-base-uncased')
        
        # Freeze weights
        for param in self.encoder.parameters():
            param.requires_grad = False
        
        # Convert to MLX (if needed)
        self.encoder_mlx = convert_to_mlx(self.encoder)
    
    def transform(self, embeddings: mx.array) -> mx.array:
        """
        Transform embeddings through DistilBERT encoder.
        
        Input:  [batch, seq_len, 768]
        Output: [batch, seq_len, 768]
        
        Note: Treat concatenated (x,y,z) as sequence
        """
        return self.encoder_mlx(embeddings)[0]  # last_hidden_state
```

#### Option B: Simple Transformer (Lightweight)

```python
class SimpleTransformerRefiner(nn.Module):
    """
    Custom lightweight transformer for refinement.
    
    Pros:
    - Lightweight (~10M parameters)
    - Direct control over architecture
    - MLX-native
    
    Cons:
    - Not pre-trained (random init)
    - May not have useful priors
    """
    
    def __init__(self, dim: int = 768, num_layers: int = 2):
        super().__init__()
        
        self.layers = [
            TransformerLayer(dim, num_heads=8)
            for _ in range(num_layers)
        ]
        
    def __call__(self, x: mx.array) -> mx.array:
        """
        Transform through transformer layers.
        
        Input:  [batch, seq_len, dim]
        Output: [batch, seq_len, dim]
        """
        for layer in self.layers:
            x = layer(x)
        return x

class TransformerLayer(nn.Module):
    """Single transformer layer."""
    
    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        self.attention = nn.MultiHeadAttention(dim, num_heads)
        self.mlp = MLP(dim, expansion=4)
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
    
    def __call__(self, x: mx.array) -> mx.array:
        # Self-attention with residual
        x = x + self.attention(self.ln1(x))
        # MLP with residual
        x = x + self.mlp(self.ln2(x))
        return x
```

**Recommended:** Start with Option B (simple transformer) for easier debugging, switch to Option A if needed.

---

### 3. Dimension Projection

**File:** `src/models/projection.py`

**Purpose:** Match dimensions between Qwen (2048) and refiner (768)

```python
class DimensionProjector(nn.Module):
    """Project Qwen embeddings to refiner dimension."""
    
    def __init__(self, input_dim: int = 2048, output_dim: int = 768):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        
        # Initialize with small random values
        # (could also use learned projection, but keep frozen for now)
        self.linear.weight = mx.random.normal(
            (output_dim, input_dim), 
            scale=0.02
        )
    
    def __call__(self, x: mx.array) -> mx.array:
        """
        Project embeddings.
        
        Input:  [batch, 2048]
        Output: [batch, 768]
        """
        return self.linear(x)
```

---

### 4. Embedding Decoder

**File:** `src/models/embedding_decoder.py`

**Purpose:** Convert final answer embedding to ARC grid

**This is the trickiest component!**

#### Challenge

Map fixed-size embedding (768-dim) → variable-size grid (3×3 to 30×30 cells × 10 colors)

#### Strategy A: Fixed Maximum Size + Crop

```python
class FixedSizeDecoder:
    """
    Decode to max size (30×30), then crop.
    
    Pro: Simple, consistent
    Con: Wasteful for small grids
    """
    
    def __init__(self, max_size: int = 30, vocab_size: int = 10):
        self.max_size = max_size
        self.vocab_size = vocab_size
        
        # Projection matrix: 768 → (30*30*10)
        self.projection = nn.Linear(
            768, 
            max_size * max_size * vocab_size
        )
    
    def decode(
        self, 
        embedding: mx.array,  # [768]
        target_shape: Tuple[int, int]  # (h, w)
    ) -> List[List[int]]:
        """
        Decode embedding to grid.
        
        Steps:
        1. Project to max size logits
        2. Reshape to [30, 30, 10]
        3. Argmax to get colors [30, 30]
        4. Crop to target size [h, w]
        """
        # Project
        logits = self.projection(embedding)  # [9000]
        
        # Reshape
        logits = logits.reshape(self.max_size, self.max_size, self.vocab_size)
        
        # Argmax
        colors = mx.argmax(logits, axis=-1)  # [30, 30]
        
        # Crop to target
        h, w = target_shape
        grid = colors[:h, :w].tolist()
        
        return grid
```

#### Strategy B: Positional Encoding + Projection

```python
class PositionalDecoder:
    """
    Decode with positional encodings.
    
    Pro: More principled
    Con: More complex
    """
    
    def __init__(self, embedding_dim: int = 768, vocab_size: int = 10):
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
    
    def decode(
        self,
        embedding: mx.array,  # [768]
        target_shape: Tuple[int, int]  # (h, w)
    ) -> List[List[int]]:
        """
        Decode with positional encodings.
        
        Steps:
        1. Generate positional encodings for each cell
        2. Combine embedding + position
        3. Project to color logits per cell
        4. Argmax to get grid
        """
        h, w = target_shape
        num_cells = h * w
        
        # Generate 2D positional encodings
        pos_encodings = self.get_2d_positional_encoding(h, w)  # [h*w, 768]
        
        # Repeat embedding for each cell
        embedding_repeated = mx.tile(embedding, [num_cells, 1])  # [h*w, 768]
        
        # Combine
        combined = embedding_repeated + pos_encodings  # [h*w, 768]
        
        # Project to color logits (learnable or heuristic)
        # For heuristic: use random projection
        proj_matrix = mx.random.normal((self.embedding_dim, self.vocab_size))
        logits = combined @ proj_matrix  # [h*w, 10]
        
        # Argmax
        colors = mx.argmax(logits, axis=-1)  # [h*w]
        
        # Reshape to grid
        grid = colors.reshape(h, w).tolist()
        
        return grid
    
    def get_2d_positional_encoding(
        self, 
        h: int, 
        w: int
    ) -> mx.array:
        """
        Generate 2D sinusoidal positional encoding.
        
        Returns: [h*w, 768]
        """
        import math
        
        # Create position indices
        positions = []
        for i in range(h):
            for j in range(w):
                positions.append([i, j])
        positions = mx.array(positions, dtype=mx.float32)  # [h*w, 2]
        
        # Sinusoidal encoding
        # (Similar to standard transformer positional encoding)
        dim = self.embedding_dim
        div_term = mx.exp(
            mx.arange(0, dim, 2) * -(math.log(10000.0) / dim)
        )
        
        pe = mx.zeros((h * w, dim))
        pe[:, 0::2] = mx.sin(positions[:, 0:1] * div_term)
        pe[:, 1::2] = mx.cos(positions[:, 1:2] * div_term)
        
        return pe
```

**Recommendation:** Start with Strategy A (fixed size + crop) for simplicity. Switch to Strategy B if results are poor.

---

### 5. TRM Recursive Reasoning Engine

**File:** `src/models/trm_recursive.py`

**Purpose:** Orchestrate the full TRM-style recursion

```python
class TRMRecursiveReasoning:
    """
    Pure embedding-space recursive reasoning.
    Faithful TRM replication with pre-trained components.
    """
    
    def __init__(
        self,
        embedder: QwenEmbedder,
        projector: DimensionProjector,
        refiner: EmbeddingRefiner,
        decoder: EmbeddingDecoder,
        num_recursions: int = 16,
        num_sub_iterations: int = 6
    ):
        self.embedder = embedder
        self.projector = projector
        self.refiner = refiner
        self.decoder = decoder
        self.N = num_recursions  # Like TRM's Nsup
        self.n = num_sub_iterations  # Like TRM's n
    
    def solve(
        self, 
        task: ARCTask
    ) -> Tuple[List[List[int]], Dict[str, Any]]:
        """
        Solve ARC task with TRM-style recursion.
        
        Algorithm (matches TRM):
        1. Encode: images → x
        2. Initialize: y=0, z=0
        3. Recurse: 16 iterations
           - Update z: 6 sub-iterations
           - Update y: 1 iteration
        4. Decode: y → grid (only once at end)
        
        Returns:
            (predicted_grid, metadata)
        """
        # [STEP 1] Encode task to embedding
        x = self._encode_task(task)  # [2048]
        x = self.projector(x)  # [768] - match refiner dim
        
        # [STEP 2] Initialize states
        dim = 768
        y = mx.zeros((dim,))  # Answer embedding
        z = mx.zeros((dim,))  # Latent embedding
        
        # Metadata tracking
        metadata = {
            'z_norms': [],
            'y_norms': [],
            'z_evolution': [],
            'y_evolution': []
        }
        
        # [STEP 3] Recursive refinement (like TRM)
        for recursion_step in range(self.N):
            # Update latent z (n sub-iterations)
            for sub_iter in range(self.n):
                # Concatenate inputs: [x, y, z] → [2304]
                concat_input = mx.concatenate([x, y, z], axis=0)
                
                # Add batch dim for refiner: [1, 3, 768]
                concat_input = concat_input.reshape(1, 3, dim)
                
                # Refine z (extract from output)
                refined = self.refiner(concat_input)  # [1, 3, 768]
                z = refined[0, 2, :]  # Take last position (z slot)
            
            # Update answer y (once per recursion)
            concat_for_y = mx.concatenate([y, z], axis=0)
            concat_for_y = concat_for_y.reshape(1, 2, dim)
            refined_y = self.refiner(concat_for_y)
            y = refined_y[0, 1, :]  # Take last position (y slot)
            
            # Track evolution
            metadata['z_norms'].append(float(mx.linalg.norm(z)))
            metadata['y_norms'].append(float(mx.linalg.norm(y)))
            
            # Optional: Store full embeddings for analysis
            if recursion_step % 4 == 0:  # Every 4 steps
                metadata['z_evolution'].append(z.tolist())
                metadata['y_evolution'].append(y.tolist())
        
        # [STEP 4] Decode ONCE at the end
        target_shape = self._get_target_shape(task)
        predicted_grid = self.decoder.decode(y, target_shape)
        
        return predicted_grid, metadata
    
    def _encode_task(self, task: ARCTask) -> mx.array:
        """
        Encode full task (train + test) to single embedding.
        
        Args:
            task: ARC task with train examples and test input
        
        Returns:
            x: Problem embedding [2048]
        """
        images = []
        
        # Add all training pairs
        for example in task.train:
            images.append(grid_to_image(example['input']))
            images.append(grid_to_image(example['output']))
        
        # Add test input
        images.append(grid_to_image(task.test[0]['input']))
        
        # Encode all images
        embeddings = self.embedder.encode_images(images)  # [n_imgs, 2048]
        
        # Pool to single embedding (mean)
        x = mx.mean(embeddings, axis=0)  # [2048]
        
        return x
    
    def _get_target_shape(self, task: ARCTask) -> Tuple[int, int]:
        """Get expected output grid shape from test input."""
        test_input = task.test[0]['input']
        h, w = len(test_input), len(test_input[0])
        return (h, w)
```

---

## Data Flow

### Complete End-to-End Flow

```
INPUT: ARC-AGI Task JSON
├── train: [
│     {input: [[0,1],[2,3]], output: [[1,0],[3,2]]},
│     {input: [[4,5],[6,7]], output: [[5,4],[7,6]]}
│   ]
└── test: [{input: [[8,9],[0,1]]}]

↓ [Grid → Image Conversion]

Images (RGB):
├── train_in_1.png (32×32 pixels, 2 colors)
├── train_out_1.png
├── train_in_2.png
├── train_out_2.png
└── test_in.png

↓ [Qwen3-VL Embedder]

Image Embeddings:
└── [5 images, 2048-dim each]

↓ [Pool to Task Embedding]

x: [2048-dim] - single problem representation

↓ [Dimension Projection]

x: [768-dim] - matched to refiner

↓ [Initialize States]

y: [768-dim] = zeros (answer)
z: [768-dim] = zeros (latent)

↓ [Recursion Loop: 16 iterations]

  Iteration 1:
  ├── Sub-iter 1: z = refine(x, y, z)
  ├── Sub-iter 2: z = refine(x, y, z)
  ├── Sub-iter 3: z = refine(x, y, z)
  ├── Sub-iter 4: z = refine(x, y, z)
  ├── Sub-iter 5: z = refine(x, y, z)
  ├── Sub-iter 6: z = refine(x, y, z)
  └── y = refine(y, z)
  
  Iteration 2:
  ├── [repeat 6 sub-iterations]
  └── y = refine(y, z)
  
  ...
  
  Iteration 16:
  ├── [repeat 6 sub-iterations]
  └── y = refine(y, z)

↓ [Final Answer Embedding]

y_final: [768-dim]

↓ [Decoder]

logits: [h × w × 10]
↓ argmax
colors: [h × w]

↓ [Grid Format]

OUTPUT: [[1, 0], [3, 2]]
```

---

## Performance Optimizations

### Memory Management

```python
# Process one task at a time
for task in tasks:
    result = solve(task)
    
    # Clear cache after each task
    mx.metal.clear_cache()

# Use no_grad for all inference
with mx.no_grad():
    embeddings = embedder.encode(images)
```

### Speed Optimizations

```python
# Pre-allocate arrays
y = mx.zeros((768,), dtype=mx.float32)
z = mx.zeros((768,), dtype=mx.float32)

# Batch operations when possible
concat_input = mx.concatenate([x, y, z], axis=0)  # Single op

# Profile slow operations
import time
start = time.time()
z = refiner(concat_input)
print(f"Refiner took {time.time() - start:.3f}s")
```

### Dimension Tracking

```python
# Always verify dimensions match
def verify_dims(x: mx.array, expected_shape: tuple, name: str):
    """Verify array dimensions."""
    if x.shape != expected_shape:
        raise ValueError(
            f"{name} shape mismatch: "
            f"got {x.shape}, expected {expected_shape}"
        )

# Use throughout code
verify_dims(x, (768,), "problem_embedding")
verify_dims(z, (768,), "latent_embedding")
verify_dims(y, (768,), "answer_embedding")
```

---

## Testing Strategy

### Unit Tests

```python
def test_embedder():
    """Test Qwen embedder."""
    embedder = QwenEmbedder()
    
    # Create test image
    img = Image.new('RGB', (32, 32), color='red')
    
    # Encode
    emb = embedder.encode_images([img])
    
    # Verify shape
    assert emb.shape == (1, 2048), f"Wrong shape: {emb.shape}"
    
    # Verify not all zeros
    assert mx.sum(mx.abs(emb)) > 0, "Embeddings are all zeros!"

def test_refiner():
    """Test refinement network."""
    refiner = SimpleTransformerRefiner(dim=768, num_layers=2)
    
    # Random input
    x = mx.random.normal((1, 3, 768))
    
    # Refine
    y = refiner(x)
    
    # Verify shape preserved
    assert y.shape == x.shape
    
    # Verify output changed
    assert not mx.allclose(x, y), "Refiner didn't transform input!"

def test_decoder():
    """Test embedding decoder."""
    decoder = FixedSizeDecoder()
    
    # Random embedding
    emb = mx.random.normal((768,))
    
    # Decode
    grid = decoder.decode(emb, target_shape=(5, 5))
    
    # Verify shape
    assert len(grid) == 5
    assert len(grid[0]) == 5
    
    # Verify valid colors (0-9)
    for row in grid:
        for color in row:
            assert 0 <= color <= 9

def test_end_to_end():
    """Test full pipeline."""
    # Load components
    embedder = QwenEmbedder()
    projector = DimensionProjector()
    refiner = SimpleTransformerRefiner()
    decoder = FixedSizeDecoder()
    
    # Create TRM
    trm = TRMRecursiveReasoning(
        embedder, projector, refiner, decoder,
        num_recursions=2,  # Just 2 for quick test
        num_sub_iterations=2
    )
    
    # Load test task
    task = create_test_task()  # Helper function
    
    # Solve
    prediction, metadata = trm.solve(task)
    
    # Verify
    assert prediction is not None
    assert len(metadata['z_norms']) == 2  # 2 recursions
    assert len(metadata['y_norms']) == 2
```

---

## Monitoring & Debugging

### Embedding Evolution Tracking

```python
def plot_embedding_evolution(metadata: Dict):
    """Visualize how embeddings evolve."""
    import matplotlib.pyplot as plt
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot norms
    ax1.plot(metadata['z_norms'], label='z (latent)')
    ax1.plot(metadata['y_norms'], label='y (answer)')
    ax1.set_xlabel('Recursion Step')
    ax1.set_ylabel('L2 Norm')
    ax1.set_title('Embedding Norms Over Recursions')
    ax1.legend()
    ax1.grid(True)
    
    # Plot norm changes
    z_changes = np.diff(metadata['z_norms'])
    y_changes = np.diff(metadata['y_norms'])
    ax2.plot(z_changes, label='z change')
    ax2.plot(y_changes, label='y change')
    ax2.set_xlabel('Recursion Step')
    ax2.set_ylabel('Norm Change')
    ax2.set_title('Embedding Changes')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('embedding_evolution.png')
```

### Logging Configuration

```python
import logging

# Setup logger
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler('trm_pure.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# Log key operations
logger.info(f"Encoding task {task.task_id}")
logger.info(f"Initial z norm: {mx.linalg.norm(z):.4f}")
logger.info(f"After 16 recursions, y norm: {mx.linalg.norm(y):.4f}")
logger.info(f"Decoded grid shape: {len(grid)}×{len(grid[0])}")
```

---

## Document Metadata

**Version:** 2.0 (Pure Embedding Approach)  
**Created:** October 21, 2025  
**Platform:** M4 MacBook Air  
**Models:** Qwen3-VL-4B-8bit + Small Transformer  
**Framework:** MLX

**Key Differences from v1.0:**
- Pure embedding operations (no text generation)
- Single decode at end (not per iteration)
- Faithful TRM architecture replication
- Simpler pipeline (2 methods vs 3)