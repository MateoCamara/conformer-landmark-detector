# Experimental Design for Acoustic Landmark Detection Paper

## Overview

This document outlines the experimental design for a comprehensive evaluation of acoustic landmark detection using deep learning. The experiments are designed to provide rigorous ablation studies suitable for publication.

---

## Proposed Experiments

### 1. Architecture Comparison (RQ1)

**Research Question**: What is the optimal model architecture for multi-class landmark detection?

| Experiment | Description | Hypothesis |
|------------|-------------|------------|
| E1 | Single multi-class (9 classes) | Baseline - shared representations |
| E2 | Per-category (5 models: V, G, S, F, N) | Category-specific features may help |
| E3 | Per-landmark (8 binary models) | Maximum specialization |

**Metrics**: Per-class F1, Macro F1, parameter count, inference time

**Expected Insight**: Trade-off between model complexity and performance. Per-landmark models may excel at rare classes but require more resources.

---

### 2. Feature Representation Comparison (RQ2)

**Research Question**: Do self-supervised speech representations outperform traditional acoustic features?

| Experiment | Features | Dim | Pretrained |
|------------|----------|-----|------------|
| E1 | Mel-spectrogram | 80 | No |
| E4 | Wav2Vec2-base | 768 | Yes |
| E5 | HuBERT-base | 768 | Yes |
| E6 | Mel + Wav2Vec2 (hybrid) | 848 | Partial |

**Metrics**: Per-class F1, Macro F1, computational cost

**Expected Insight**: SSL features may capture phonetic information better, but mel features are more interpretable and lightweight.

---

### 3. Training Strategy Ablations (RQ3)

**Research Question**: Which training techniques contribute most to performance?

| Experiment | Ablation | Expected Impact |
|------------|----------|-----------------|
| E1 | Full pipeline (baseline) | - |
| E7 | No augmentation | Worse generalization |
| E8 | Focal loss instead of weighted CE | Better on rare classes |
| E9 | Hard labels instead of soft | Lower tolerance to annotation noise |
| E10 | No class weighting | Worse on minority classes |

**Metrics**: Per-class F1, learning curves, generalization gap

---

### 4. Model Capacity Study (RQ4)

**Research Question**: How does model size affect performance?

| Experiment | Layers | d_model | d_ff | Parameters |
|------------|--------|---------|------|------------|
| E11 (Small) | 6 | 128 | 512 | ~2.5M |
| E1 (Medium) | 12 | 256 | 1024 | ~18M |
| E12 (Large) | 18 | 384 | 1536 | ~60M |

**Metrics**: F1 vs. parameters, training time, overfitting tendency

---

### 5. Data Source Analysis (RQ5)

**Research Question**: How do different data types affect model performance?

| Experiment | Training Data | Test Data |
|------------|---------------|-----------|
| E1 | All (VCV + Words) | All |
| E13 | VCV syllables only | All |
| E14 | Real words only | All |

**Additional Analysis**:
- Cross-domain evaluation (train on VCV, test on words, and vice versa)
- Per-speaker generalization

---

### 6. Pretraining + Finetuning (RQ6) - For Synthetic Data

**Research Question**: Does pretraining on synthetic data improve performance on real data?

| Experiment | Phase 1 | Phase 2 |
|------------|---------|---------|
| E1 | - | Train on real |
| E15 | Pretrain on synthetic | - |
| E16 | Pretrain on synthetic | Finetune on real |

**Finetuning strategies to compare**:
1. Full finetuning (all parameters)
2. Frozen encoder (only classifier)
3. Gradual unfreezing
4. Lower learning rate (1e-5 vs 1e-4)

**Metrics**: F1, learning speed, data efficiency (how much real data needed?)

---

### 7. Post-Processing Analysis (RQ7)

**Research Question**: How much does threshold optimization contribute?

| Approach | Description |
|----------|-------------|
| Global 0.5 | Fixed threshold for all classes |
| Global optimal | Single threshold optimized on validation |
| Per-class optimal | Different threshold per landmark |

**Already completed**: Per-class thresholds gave +2.3% improvement.

---

## Suggested Additional Experiments

### A. Annotation Tolerance Analysis

Evaluate model performance at different tolerance windows:
- 5ms, 10ms, 15ms, 20ms, 25ms, 30ms, 40ms, 50ms

Plot F1 vs. tolerance curve per landmark class. This shows which landmarks have more temporal precision.

### B. Error Analysis

1. **Confusion Analysis**: Which landmarks are confused with each other?
2. **Timing Error Distribution**: Are errors early or late?
3. **Failure Cases**: Analyze files with worst performance

### C. Cross-Lingual Evaluation (if applicable)

If your synthetic data is from a TTS system:
- Does the model trained on synthesized English transfer to real Spanish?
- Language-independent vs. language-specific landmarks?

### D. Comparison with Classical Methods

Compare against traditional landmark detection:
- Energy-based detection
- Zero-crossing rate
- Spectral flux methods
- HMM-based approaches

### E. Real-Time Feasibility

Measure inference latency:
- Frames per second on GPU
- Frames per second on CPU
- Minimum latency for streaming (causal model variant)

---

## Recommended Paper Structure

```
1. Introduction
   - Acoustic landmarks in speech science
   - Motivation for deep learning approach

2. Related Work
   - Classical landmark detection
   - Deep learning for speech analysis
   - Self-supervised speech representations

3. Method
   3.1 Dataset Description
   3.2 Feature Extraction
   3.3 Model Architecture (Conformer)
   3.4 Training Procedure (soft labels, augmentation, etc.)
   3.5 Post-Processing (per-class thresholds)

4. Experiments
   4.1 Experimental Setup
   4.2 Architecture Comparison (RQ1)
   4.3 Feature Comparison (RQ2)
   4.4 Training Ablations (RQ3)
   4.5 Pretraining on Synthetic Data (RQ6)
   4.6 Post-Processing Analysis (RQ7)

5. Results and Discussion
   - Main findings
   - Per-landmark analysis
   - Error analysis

6. Conclusion
```

---

## Running the Experiments

### Quick Start

```bash
# List all available experiments
python scripts/run_experiments.py --list

# Run architecture comparison
python scripts/run_experiments.py --experiment architecture

# Run all per-landmark models
python scripts/run_experiments.py --experiment per_landmark

# Run feature comparison
python scripts/run_experiments.py --experiment features

# Run ablation studies
python scripts/run_experiments.py --experiment ablations

# Dry run (create configs without training)
python scripts/run_experiments.py --experiment all --dry-run
```

### Recommended Order

1. **E1** (baseline) - Establish baseline performance
2. **E7-E10** (ablations) - Understand contribution of each component
3. **E2, E3** (architecture) - Find best architecture
4. **E4-E6** (features) - Compare feature types
5. **E11-E12** (model size) - Capacity analysis
6. **E13-E14** (data source) - Data analysis
7. **E15-E16** (pretraining) - When synthetic data is ready

---

## Statistical Significance

For publication, consider:

1. **Multiple runs**: Run each experiment 3-5 times with different seeds
2. **Confidence intervals**: Report mean ± std
3. **Statistical tests**: Paired t-test or Wilcoxon signed-rank test
4. **Effect sizes**: Cohen's d for comparisons

Add to `run_experiments.py`:
```python
--seeds 42,123,456,789,1000  # Run with multiple seeds
```

---

## Expected Results Summary

Based on current baseline (E1):

| Experiment | Expected Change | Reason |
|------------|-----------------|--------|
| E2 (per-category) | ±2% | Trade-off between specialization and data |
| E3 (per-landmark) | +5-10% on rare classes | More focused training |
| E4-E5 (SSL features) | +3-5% | Phonetic knowledge from pretraining |
| E7 (no augmentation) | -5-10% | Overfitting |
| E8 (focal loss) | +2-3% on rare classes | Better handling of imbalance |
| E9 (hard labels) | -2-3% | Less tolerance to annotation noise |
| E15-E16 (pretrain+finetune) | +5-10% | More training data |

---

## Contact

For questions about the experimental design, contact: mateo.camara.largo@alumnos.upm.es
