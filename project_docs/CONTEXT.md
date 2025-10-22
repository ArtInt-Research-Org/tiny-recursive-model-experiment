# Context Document: TRM-Inspired Recursive Reasoning Experiment

## Overview

This document provides complete context for an experiment implementing recursive reasoning with Small Language Models (SLMs), inspired by the Tiny Recursive Model (TRM) paper, using multimodal capabilities to solve visual reasoning puzzles.

---

## Background

### The TRM Paper

**Paper:** "Less is More: Recursive Reasoning with Tiny Networks"  
**Authors:** Alexia Jolicoeur-Martineau (Samsung SAIL Montreal)  
**URL:** https://arxiv.org/pdf/2510.04871  
**Publication Date:** October 6, 2025

**Key Findings:**
- TRM achieves 45% accuracy on ARC-AGI-1 with only 7M parameters
- Outperforms large language models (Deepseek R1, o3-mini, Gemini 2.5 Pro) on reasoning tasks
- Uses recursive refinement in embedding space with deep supervision
- Trained on small datasets (~1000 examples) with heavy augmentation

**Core Architecture:**
- 2-layer transformer network (intentionally tiny)
- Two latent states:
  - `y`: embedded answer representation
  - `z`: latent reasoning feature (working memory)
- Recursive refinement: Updates `z` multiple times (n=6), then updates `y` once
- Deep supervision: Up to 16 supervision steps per problem
- Early stopping via Adaptive Computational Time (ACT)

**Key Principle:** Everything stays in embedding/vector space during recursion. Decoding to tokens happens only for loss computation and final output.

### Why This Matters

TRM demonstrates that:
1. **Small models can outperform large models** on reasoning tasks
2. **Recursive refinement in embedding space** is highly effective
3. **Latent state (z) as working memory** enables iterative improvement
4. **Deep supervision** allows learning very deep reasoning without memory costs

---

## Research Question

**Can we replicate TRM's recursive reasoning principles using pre-trained models in pure embedding space, without task-specific training?**

Our approach:
- **Extract** Qwen3-VL-4B's embedding layer (frozen - for initial encoding)
- **Use** pre-trained small transformer for embedding refinement (frozen - for recursion)
- **Operate** entirely in embedding space (like TRM)
- **Decode** only at the end (like TRM)
- **No training** - combine pre-trained components

Key similarity to TRM:
- ✅ Pure embedding space operations
- ✅ Recursive refinement with latent state
- ✅ Decode only for final output
- ✅ Multiple supervision-like steps (16 recursions)

Key difference from TRM:
- ❌ No task-specific training (use pre-trained components)
- ❌ Different model sizes (4B encoder + small refiner vs 7M custom)

---

## Selected Model: Qwen3-VL-4B

**Model:** Qwen3-VL-4B-Instruct  
**MLX Version:** https://huggingface.co/mlx-community/Qwen3-VL-4B-Instruct-8bit  
**Release Date:** October 15, 2025

**Why Qwen3-VL-4B:**
1. **Multimodal embeddings** - can encode images directly
2. **Strong vision backbone** - SigLIP-style vision encoder
3. **2048-dim embeddings** - rich representation space
4. **MLX support** - runs efficiently on M4
5. **Extractable embeddings** - can access hidden states

**Our Usage:**
- Extract embedding layer (frozen)
- Use only for encoding inputs (images → embeddings)
- Do NOT use for text generation during recursion
- Decode only at final step

## Refinement Network

**Model:** DistilBERT-base or similar small transformer  
**Size:** ~60-80M parameters  
**Purpose:** Refine embeddings in recursion loop

**Why a Small Pre-trained Transformer:**
1. **Already trained** - no training needed
2. **Small enough** - fast on M4 (~60M params)
3. **Transformer architecture** - can process embeddings
4. **Available in MLX** - or easily portable

**Our Usage:**
- Take x, y, z embeddings as input
- Transform through transformer layers
- Output refined z and y embeddings
- No decoding - stays in embedding space

---

## Benchmark: ARC-AGI

### What is ARC-AGI?

**Full Name:** Abstraction and Reasoning Corpus for Artificial General Intelligence  
**Creator:** François Chollet (Google)  
**URL:** https://github.com/fchollet/ARC-AGI  
**Prize:** $1M for achieving 85%+ accuracy

**Task Format:**
- Visual grid transformation puzzles (up to 30×30 grids)
- 2-3 input-output demonstration pairs per task
- Predict 1-2 test outputs
- Tests abstract pattern recognition, not knowledge

**Variants:**
- **ARC-AGI-1** (2019): 400 training, 400 evaluation tasks - **Our target**
- **ARC-AGI-2** (2024): 560 training, 560 evaluation tasks (much harder)

**Why ARC-AGI:**
1. Same benchmark used in TRM paper (direct comparison possible)
2. Pure reasoning task (minimal language/knowledge requirements)
3. Clear success metric (exact grid match)
4. Visual puzzles suited to multimodal models
5. Small dataset (can iterate quickly)

**TRM's Results on ARC-AGI:**
- ARC-AGI-1: 44.6% accuracy (7M params)
- ARC-AGI-2: 7.8% accuracy (7M params)

---

## Key Concepts from Discussion

### 1. Latent State (z) in Neural Networks

In TRM:
- **z** is a dense vector (512-dim embedding)
- Stores "working memory" / intermediate reasoning
- NOT decodable to human-readable output (shows garbage if decoded)
- Updated recursively: `z = network(x, y, z)`
- Carries information across supervision steps

### 2. Our Approach: Pure Embedding Space

**We replicate TRM's approach faithfully:**

```python
# Extract embeddings from Qwen3-VL (frozen)
x = qwen_embedder(problem_images)  # 2048-dim

# Initialize states
y = init_answer_embedding()  # 768-dim (DistilBERT size)
z = init_latent_embedding()  # 768-dim

# Recursion in pure embedding space (NO TEXT)
for iteration in range(16):
    # Update latent (like TRM)
    z = refinement_net(concat(x, y, z))
    
    # Update answer (like TRM)
    y = refinement_net(concat(y, z))
    
    # NO DECODING - stays in embedding space

# ONLY decode at the very end
final_answer = decode_to_grid(y)
```

**Key principles:**
- ✅ Everything in embedding space during recursion
- ✅ Latent z and answer y as vectors
- ✅ Decode only once at end
- ✅ Matches TRM's information flow

### 3. Recursive Reasoning Loop

**TRM's approach:**
```python
for supervision_step in range(16):
    for i in range(6):
        z = network(x, y, z)  # Update latent
    y = network(y, z)  # Update answer
    # Decode only for loss
    loss = cross_entropy(output_head(y), y_true)
    y, z = y.detach(), z.detach()  # Carry forward
```

**Our approach (structurally identical):**
```python
for recursion_step in range(16):
    # Update latent z (multiple sub-iterations)
    for i in range(6):
        z = refinement_net.encode(concat(x, y, z))
    
    # Update answer y (once per recursion)
    y = refinement_net.encode(concat(y, z))
    
    # NO decoding during loop
    # Just continue with embeddings

# Decode only at end
final_grid = decoder(y)
```

### 4. Why This Works Without Training

**TRM learns:**
- How to refine embeddings optimally
- Task-specific representations for z and y
- When to update vs when to stabilize

**We use pre-trained knowledge:**
- DistilBERT already knows how to transform embeddings
- Qwen3-VL embeddings already capture visual patterns
- We don't optimize, but we replicate the structure

**The hypothesis:**
Pre-trained transformers have learned general embedding refinement through their training. We can leverage this without task-specific fine-tuning.

---

## Technical Constraints

### Platform: M4 MacBook Air

**Hardware:**
- Apple M4 chip (Apple Silicon)
- Unified memory (likely 16GB or 24GB)
- Neural Engine support via MLX

**Software Stack:**
- **MLX:** Apple's ML framework for Apple Silicon
- **MLX-LM:** Language model utilities for MLX
- **Python 3.10+**

**Model Size Considerations:**
- Qwen3-VL-4B-8bit: ~2-3GB memory footprint
- Leaves ~13GB for inference and embeddings
- Should run comfortably on M4

---

## Experiment Design Philosophy

### Core Principles

1. **Start Simple, Add Complexity**
   - Phase 1: Baseline (direct prompting)
   - Phase 2: Simple recursion (self-critique)
   - Phase 3: Embedding-enhanced (memory retrieval)

2. **Measure Everything**
   - Accuracy at each iteration
   - Answer changes per problem
   - Memory retrieval effectiveness
   - Convergence patterns

3. **Quick Iteration**
   - Use validation set first (smaller)
   - Test on 10-50 examples initially
   - Scale to full evaluation once working

4. **Interpretability**
   - Log all reasoning traces
   - Visualize grid transformations
   - Track embedding similarities

---

## Success Criteria

### Minimum Viable Success
- ✅ Extract Qwen3-VL embeddings successfully
- ✅ Implement pure embedding-space recursion
- ✅ Decode only at final step
- ✅ Run on M4 MacBook Air

### Good Success
- ✅ Achieve >1% accuracy on ARC-AGI (proves concept works)
- ✅ Show improvement over random baseline (0.25%)
- ✅ Demonstrate 16 recursions complete successfully
- ✅ Memory usage <10GB

### Excellent Success
- ✅ Achieve 3-5% accuracy (competitive with text-based approaches)
- ✅ Show that embeddings evolve meaningfully across recursions
- ✅ Identify when recursion helps vs hurts
- ✅ Demonstrate this approach is viable

### Realistic Expectations
- **Random baseline:** 0.25% (1/4 for 4 output options on average)
- **Our baseline (no recursion):** 0.5-2% (better than random)
- **With embedding recursion:** 2-5% expected
- **TRM achieved:** 44.6% (but trained from scratch for 60K epochs)

**Note:** We expect much lower accuracy than TRM because:
1. No task-specific training
2. Using pre-trained components not optimized for this
3. Qwen3-VL + DistilBERT not trained to work together
4. This is a proof-of-concept, not optimized system

**Success is:** Showing the pure embedding approach works at all, not matching TRM's accuracy

---

## Related Work & References

### Papers
1. **TRM Paper:** https://arxiv.org/pdf/2510.04871
2. **ARC-AGI Paper:** Chollet, F. (2019). "On the Measure of Intelligence"
3. **Self-Refine:** Madaan et al. (2023). "Self-Refine: Iterative Refinement with Self-Feedback"
4. **Reflexion:** Shinn et al. (2023). "Reflexion: Language Agents with Verbal Reinforcement Learning"

### Models
1. **Qwen3-VL-4B Official:** https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct
2. **Qwen3-VL-4B MLX (8-bit):** https://huggingface.co/mlx-community/Qwen3-VL-4B-Instruct-8bit
3. **Gemma-3 Family:** https://huggingface.co/google/gemma-3-270m

### Datasets
1. **ARC-AGI Repository:** https://github.com/fchollet/ARC-AGI
2. **ARC Prize:** https://arcprize.org/

### Tools
1. **MLX Framework:** https://github.com/ml-explore/mlx
2. **MLX-LM:** https://github.com/ml-explore/mlx-examples/tree/main/llms
3. **Sentence Transformers:** https://www.sbert.net/

---

## Next Steps

See accompanying documents:
- **Prompt.MD** - Instructions for AI coding assistant
- **PRD.md** - Product requirements and specifications
- **TDD.md** - Technical design and architecture
- **TODO.md** - Actionable task list

---

## Document Metadata

- **Created:** Based on conversation dated October 21, 2025
- **Purpose:** Provide complete context for TRM-inspired recursive reasoning experiment
- **Target Platform:** M4 MacBook Air with MLX
- **Target Model:** Qwen3-VL-4B-Instruct-8bit
- **Target Benchmark:** ARC-AGI-1 (400 evaluation tasks)
- **Expected Timeline:** 1-2 weeks for initial results