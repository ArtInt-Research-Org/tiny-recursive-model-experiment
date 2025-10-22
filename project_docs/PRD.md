# Product Requirements Document: Pure Embedding-Space TRM Replication

## Executive Summary

**Product Name:** TRM-Pure (Tiny Recursive Model - Pure Embedding Replication)  
**Version:** 1.0  
**Platform:** M4 MacBook Air (Apple Silicon)  
**Models:** Qwen3-VL-4B-8bit (embedder) + Small Transformer (refiner)  
**Benchmark:** ARC-AGI-1 (400 evaluation tasks)  
**Timeline:** 2 weeks for proof-of-concept

---

## Problem Statement

The TRM paper demonstrated that small models (7M parameters) can achieve 44.6% accuracy on ARC-AGI through recursive reasoning in pure embedding space, but requires training from scratch (60K epochs).

**Challenge:** Can we replicate TRM's pure embedding-space approach using pre-trained models without task-specific training?

---

## Goals & Objectives

### Primary Goal
Demonstrate that TRM's recursive reasoning architecture can be replicated using pre-trained components operating entirely in embedding space, without task-specific training.

### Success Metrics

**Minimum Success (Proof-of-Concept):**
- ✅ Extract embeddings from Qwen3-VL successfully
- ✅ Implement 16-step pure embedding recursion
- ✅ Decode only at final step
- ✅ Achieve >0.25% accuracy (better than random guessing)

**Target Success:**
- ✅ Achieve 1-3% accuracy on ARC-AGI
- ✅ Demonstrate embeddings evolve meaningfully across recursions
- ✅ Run efficiently on M4 (<10GB memory)
- ✅ Complete evaluation in reasonable time (<5 hours for 400 tasks)

**Stretch Success:**
- ✅ Achieve 3-5% accuracy
- ✅ Identify task patterns that benefit from recursion
- ✅ Match or exceed basic prompting approaches
- ✅ Demonstrate approach is viable for other tasks

---

## User Personas

### Primary: AI Research Engineer
- Wants to test TRM principles without training
- Has M4 MacBook Air
- Comfortable with MLX and embeddings
- Values faithful replication of architectures

### Secondary: ML Researcher
- Interested in pure embedding-space reasoning
- May adapt for different models or tasks
- Needs reproducible results

---

## Functional Requirements

### FR1: Embedding Extraction
**Priority:** P0 (Critical)

Extract embeddings from Qwen3-VL-4B vision encoder:
- Load Qwen3-VL-4B-Instruct-8bit via MLX
- Access vision tower for image encoding
- Convert ARC grids → images → embeddings
- Output: 2048-dim embeddings per image

**Acceptance Criteria:**
- [ ] Successfully extract vision embeddings
- [ ] Process multiple images (train + test examples)
- [ ] Pool to single problem embedding
- [ ] Embeddings are meaningful (not random)

---

### FR2: Refinement Network
**Priority:** P0 (Critical)

Load and use small pre-trained transformer for refinement:
- Load DistilBERT or similar (~60-80M params)
- Accept concatenated embeddings as input
- Output refined embeddings (same dimension)
- Support 16 × 6 = 96 refinement operations per task

**Acceptance Criteria:**
- [ ] Load pre-trained small transformer
- [ ] Accept variable-length concatenated inputs
- [ ] Output embeddings of correct dimension (768)
- [ ] Run efficiently on M4 (<1s per refinement)

---

### FR3: Pure Embedding Recursion
**Priority:** P0 (Critical)

Implement TRM-style recursion in pure embedding space:
- Initialize y (answer) and z (latent) as zero vectors
- Recursive loop: 16 iterations
  - Sub-loop: Update z 6 times using refiner
  - Update y once using refiner
- NO text generation during recursion
- NO decoding until final step

**Acceptance Criteria:**
- [ ] Implement 16-iteration recursion loop
- [ ] 6 sub-iterations for z per main iteration
- [ ] All operations in embedding space (mx.array)
- [ ] Track embedding evolution (norms, statistics)
- [ ] No text/tokens generated mid-loop

---

### FR4: Embedding Decoder
**Priority:** P0 (Critical)

Decode final answer embedding to ARC grid:
- Input: 768-dim answer embedding (y)
- Output: 2D grid of integers (0-9)
- Handle variable grid sizes (3×3 to 30×30)
- Work with only embedding information

**Acceptance Criteria:**
- [ ] Decode embedding to grid format
- [ ] Support variable grid sizes
- [ ] Output valid ARC color indices (0-9)
- [ ] Handle edge cases gracefully

---

### FR5: Data Pipeline
**Priority:** P1 (High)

Load and process ARC-AGI dataset:
- Load 400 evaluation tasks from JSON
- Convert grids to images (ARC color palette)
- Validate grid formats
- Support iteration over tasks

**Acceptance Criteria:**
- [ ] Load all 400 evaluation tasks
- [ ] Convert grids to images correctly
- [ ] Handle various grid sizes
- [ ] Provide clean task iteration

---

### FR6: Baseline Evaluation
**Priority:** P1 (High)

Evaluate without recursion (direct encode-decode):
- Encode task to embedding
- Decode directly to grid (no refinement)
- Measure accuracy
- Establish floor performance

**Acceptance Criteria:**
- [ ] Run baseline on all 400 tasks
- [ ] Measure accuracy (expected: 0.5-2%)
- [ ] Save results for comparison
- [ ] Complete in <30 minutes

---

### FR7: Recursive Evaluation
**Priority:** P1 (High)

Evaluate with full 16-step recursion:
- Run TRM-style recursion on each task
- Track embedding evolution
- Measure accuracy improvement over baseline
- Log metadata (norms, iterations, etc.)

**Acceptance Criteria:**
- [ ] Run recursive on all 400 tasks
- [ ] Track all 16 recursion steps
- [ ] Measure accuracy
- [ ] Compare to baseline
- [ ] Complete in <5 hours

---

### FR8: Analysis & Visualization
**Priority:** P2 (Medium)

Analyze results and embedding evolution:
- Compare baseline vs recursive accuracy
- Visualize embedding norm evolution
- Identify tasks where recursion helps
- Statistical significance testing

**Acceptance Criteria:**
- [ ] Generate comparison tables
- [ ] Plot embedding evolution
- [ ] Identify success patterns
- [ ] Document findings

---

## Non-Functional Requirements

### NFR1: Performance
- **Embedding extraction:** <5s per task
- **Recursion (16 steps):** <60s per task
- **Full evaluation:** <5 hours for 400 tasks
- **Memory usage:** <10GB peak on M4

### NFR2: Correctness
- **Dimension consistency:** All embedding operations match dimensions
- **No text generation:** Verify no text produced during recursion
- **Single decode:** Verify decode happens only once at end
- **Reproducibility:** Same inputs → same outputs

### NFR3: Maintainability
- **Clear architecture:** Separate embedder, refiner, decoder
- **Type hints:** All functions typed
- **Documentation:** Docstrings explain why, not just what
- **Testable:** Unit tests for each component

### NFR4: Debuggability
- **Logging:** Track embedding norms at each step
- **Visualization:** Save embedding evolution plots
- **Error handling:** Graceful failures with informative messages
- **Metrics:** Track what works and what doesn't

---

## Technical Constraints

### Hardware
- **Platform:** M4 MacBook Air
- **RAM:** 16GB or 24GB unified memory
- **Storage:** ~5GB for models + data

### Software
- **OS:** macOS 14+
- **Python:** 3.10+
- **Framework:** MLX (optimized for Apple Silicon)
- **Dependencies:** MLX-VLM, NumPy, Pillow

### Models
- **Embedder:** Qwen3-VL-4B-Instruct-8bit (~3GB)
- **Refiner:** DistilBERT or similar (~200MB)
- **Combined:** <4GB total

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────┐
│                   ARC-AGI Task                      │
│          (train examples + test input)              │
└──────────────────┬──────────────────────────────────┘
                   │
          ┌────────▼────────┐
          │  Grid → Image   │
          │   Conversion    │
          └────────┬────────┘
                   │
          ┌────────▼────────┐
          │  Qwen3-VL       │
          │  Embedder       │
          │  (Frozen)       │
          └────────┬────────┘
                   │
              [x: 2048-dim]
                   │
          ┌────────▼────────┐
          │  Initialize     │
          │  y=0, z=0       │
          │  (768-dim)      │
          └────────┬────────┘
                   │
          ┌────────▼────────────────────┐
          │   Recursion Loop (16×)      │
          │                             │
          │  ┌──────────────────────┐   │
          │  │  Sub-loop (6×)       │   │
          │  │  z = refine(x,y,z)   │   │
          │  └──────────────────────┘   │
          │                             │
          │  y = refine(y, z)           │
          │                             │
          │  (All in embedding space)   │
          └────────┬────────────────────┘
                   │
              [y: 768-dim]
                   │
          ┌────────▼────────┐
          │  Decoder        │
          │  y → Grid       │
          └────────┬────────┘
                   │
          ┌────────▼────────┐
          │  Predicted      │
          │  Grid Output    │
          └─────────────────┘
```

---

## Data Requirements

### Input Data
- **Dataset:** ARC-AGI-1 evaluation set
- **Format:** JSON with grid arrays
- **Size:** 400 tasks
- **Grid sizes:** 3×3 to 30×30
- **Colors:** 10 colors (0-9)

### Output Data
- **Results:** JSON with predictions and metadata
- **Logs:** Embedding evolution traces
- **Visualizations:** Embedding norm plots
- **Size:** ~100MB total

---

## Phases & Milestones

### Phase 1: Component Setup (Days 1-3)
**Milestone:** All components load and run individually

- [ ] Extract Qwen3-VL embeddings
- [ ] Load refinement network
- [ ] Implement decoder
- [ ] Test each component independently

### Phase 2: Integration (Days 4-5)
**Milestone:** End-to-end pipeline works on 1 task

- [ ] Connect embedder → refiner → decoder
- [ ] Run single task through full pipeline
- [ ] Verify embeddings evolve
- [ ] Debug dimension mismatches

### Phase 3: Baseline (Days 6-7)
**Milestone:** Baseline accuracy measured

- [ ] Implement baseline (no recursion)
- [ ] Run on 50 tasks (validation)
- [ ] Run on 400 tasks (full eval)
- [ ] Document baseline performance

### Phase 4: Recursion (Days 8-11)
**Milestone:** Recursive method working

- [ ] Implement 16-step recursion
- [ ] Test on 10 tasks
- [ ] Run on 50 tasks
- [ ] Run on 400 tasks (if promising)

### Phase 5: Analysis (Days 12-14)
**Milestone:** Complete results and documentation

- [ ] Compare baseline vs recursive
- [ ] Analyze embedding evolution
- [ ] Visualize results
- [ ] Document findings and limitations

---

## Risks & Mitigations

### Technical Risks

**Risk 1: Decoder doesn't work**
- **Impact:** High - can't get grid output
- **Probability:** High
- **Mitigation:** 
  - Try multiple decoder architectures
  - Use fixed-size projection
  - Fall back to autoregressive if needed

**Risk 2: Embeddings don't evolve meaningfully**
- **Impact:** High - recursion has no effect
- **Probability:** Medium
- **Mitigation:**
  - Add learnable components (small adapters)
  - Try different refinement networks
  - Adjust recursion parameters (more/fewer steps)

**Risk 3: Accuracy very low (<0.5%)**
- **Impact:** Medium - hard to show value
- **Probability:** Medium
- **Mitigation:**
  - This is expected for zero-shot
  - Focus on proof-of-concept
  - Document architectural insights

**Risk 4: Memory overflow on M4**
- **Impact:** High - can't run experiments
- **Probability:** Low
- **Mitigation:**
  - Use 8-bit quantization
  - Clear cache between tasks
  - Process one task at a time

---

## Success Criteria Summary

### Must Have (Proof-of-Concept)
- ✅ Pure embedding recursion implemented
- ✅ Runs on M4 MacBook Air
- ✅ Better than random (>0.25%)
- ✅ Demonstrates approach is feasible

### Should Have
- ✅ Achieve 1-2% accuracy
- ✅ Show embeddings evolve across recursions
- ✅ Complete analysis and documentation
- ✅ Identify limitations clearly

### Nice to Have
- ✅ Achieve 3-5% accuracy
- ✅ Match or exceed baseline text approaches
- ✅ Transferable insights to other benchmarks
- ✅ Publication-quality results

---

## Out of Scope

The following are explicitly **not** in scope for v1.0:

❌ Training any components (all pre-trained)  
❌ Fine-tuning on ARC-AGI training set  
❌ Multi-model ensembles  
❌ Extensive hyperparameter tuning  
❌ ARC-AGI-2 (harder benchmark)  
❌ Other reasoning benchmarks  
❌ Web UI or interactive demo  

These may be considered for future versions if proof-of-concept succeeds.

---

## Approval & Sign-off

**Document Version:** 2.0 (Revised for pure embedding approach)  
**Created:** October 21, 2025  
**Status:** Ready for Implementation

This PRD defines the complete scope for the pure embedding-space TRM replication on M4 MacBook Air using Qwen3-VL-4B + small refinement network.

---

## Appendix: Key Differences from Original PRD

**Original approach:**
- Text generation at each iteration
- Hybrid text + embeddings
- Semantic memory with retrieval
- 3 methods (baseline, recursive, embedding-enhanced)

**Revised approach:**
- Pure embedding space (no text during recursion)
- Faithful TRM replication
- Single decode at end
- 2 methods (baseline, recursive)

**Why revised:**
User specifically requested pure embedding approach to faithfully replicate TRM's architecture, not agentic text-based approach.