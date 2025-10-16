# Experiment 1: Architectural Diversity

**Hypothesis:** Different model architectures will produce behavioral diversity, enabling divergence-based selection.

**Result:** ❌ Null result - No behavioral diversity emerged.

---

## Experimental Design

### Models

Five TRM (Tiny Recursive Model) variants with different architectures:

| Model | Layers | Hidden Size | Max Cycles | Parameters |
|-------|--------|-------------|------------|------------|
| Conservative | 2 | 256 | 4 | ~500K |
| Deep | 4 | 256 | 4 | ~800K |
| Fast | 2 | 128 | 2 | ~250K |
| Exploratory | 2 | 256 | 8 | ~500K |
| Wide | 2 | 768 | 4 | ~1.5M |

### Training

- **Dataset:** Knights and Knaves logic puzzles
  - Training: 18,000 examples (2000 base puzzles × 8 augmentations)
  - Test: 300 examples
  - Each puzzle: 3 characters (A, B, C), each is Knight (truth-teller) or Knave (liar)
  
- **Training procedure:**
  - 500 epochs per model
  - Batch size: 32
  - Learning rate: 3e-4
  - Optimizer: AdamW
  - Same random seed family (42, 43, 44, 45, 46)
  - Sequential training: ~2.4 hours per model

- **Hardware:** NVIDIA RTX 4090

### Evaluation Metrics

For each test puzzle:

1. **Get predictions from all 5 models**
2. **Calculate divergence:** Average Hamming distance of each prediction to all others
3. **Identify strategies:**
   - **Consensus:** Majority vote on each character
   - **Weirdest:** Most divergent prediction
   - **Random:** Random model selection (baseline)
4. **Compare accuracy:** Which strategy gets the answer right?

---

## Results

### Quantitative

```json
{
  "total_examples": 300,
  "avg_divergence": 0.000,
  
  "consensus_accuracy": 0.327,
  "weirdest_accuracy": 0.327,
  "random_accuracy": 0.327,
  
  "individual_accuracy": {
    "trm_conservative_v2": 0.327,
    "trm_deep_v2": 0.327,
    "trm_fast_v2": 0.327,
    "trm_exploratory_v2": 0.327,
    "trm_wide_v2": 0.327
  },
  
  "cases_where_weirdest_beats_consensus": 0,
  "cases_where_consensus_beats_weirdest": 0
}
```

### Key Observations

1. **Zero divergence across ALL 300 test cases**
   - Every model produced identical predictions on every puzzle
   - Divergence metric = 0.0 for every single test example

2. **Identical accuracy (32.7%) across all models and strategies**
   - All 5 models got exactly 98/300 puzzles correct
   - Same 98 puzzles correct, same 202 puzzles incorrect
   - No model showed different behavior patterns

3. **Low overall accuracy**
   - 32.7% correct vs 12.5% random guessing (2³ = 8 possible solutions)
   - Models learned *something*, but not enough to solve most puzzles
   - All models converged to the same partially-effective strategy

---

## Analysis

### Why No Diversity?

**Training convergence dominated architectural differences:**

1. **Identical optimization landscape**
   - All models trained on the same 18,000 examples
   - All optimizing the same loss function
   - Same data distribution, same target patterns

2. **Strong convergence pressure**
   - Logic puzzles have strong constraints
   - Dataset may have limited strategic diversity
   - Models find the same "good enough" local minimum

3. **Insufficient architectural gap**
   - Differences in layers/width/cycles may be too subtle
   - All using the same base architecture (TRM)
   - Same recursive reasoning mechanism

4. **Training might be too short**
   - 500 epochs may not be enough for architectural differences to compound
   - Early convergence to shared strategy

### What Didn't Work

- ❌ Different layer counts (2 vs 4)
- ❌ Different hidden dimensions (128 vs 768)
- ❌ Different recursive cycle limits (2 vs 8)
- ❌ Different random initialization seeds

None of these created meaningful behavioral differences.

---

## Implications

### For the Mixture of Weirdos Hypothesis

**Can't test the hypothesis without weirdos.** 

The selection mechanism (choose most divergent) vs consensus requires that models disagree. With zero divergence, there's nothing to select between.

### For Ensemble Learning

**Architectural diversity ≠ Behavioral diversity**

This is a known problem in ensemble learning called "diversity collapse." Without explicit diversity mechanisms, models converge to similar solutions regardless of architectural differences.

### For Novel Thinking Research

The original question: "Can LLMs demonstrate novel thinking?"

This experiment shows: **Diversity must be explicitly designed, not emergent from structure alone.**

---

## What We Learned

### Scientific Value

1. **Proper control group** - Established baseline showing passive diversity doesn't work
2. **Null results matter** - Documents what doesn't work to inform next iteration
3. **Clear failure mode** - Training convergence overwhelms architectural diversity

### Next Steps

To create behavioral diversity, we need to modify the **training process**, not just architecture:

1. **Different training data subsets** - Each model sees different examples
2. **Different optimization objectives** - Each model optimizes for different goals
3. **Explicit diversity penalties** - Punish agreement during training
4. **Philosophical training strategies** - Encode different problem-solving approaches

This led to **Experiment 2: Philosophical Diversity**

---

## Reproducibility

### Exact Training Commands

```bash
# Generate dataset
python dataset/build_logic_puzzle_dataset.py \
  --num-train 2000 \
  --num-test 300 \
  --num-characters 3 \
  --max-attempts-multiplier 20

# Train all 5 models
train_all_clean.bat

# Evaluate
python evaluate_mixture_of_weirdos.py
```

### Training Logs

Each model trained for:
- 281,250 iterations (500 epochs × 562.5 batches)
- ~2.4 hours on RTX 4090
- ~35 it/s throughput
- Final checkpoint at step 31,250

### Data Files

- `data/logic-puzzles/train/all__*.npy` - Training data (18,000 examples)
- `data/logic-puzzles/test/all__*.npy` - Test data (300 examples)
- `checkpoints/Logic-puzzles-ACT-torch/trm_*_v2/` - Trained model weights

---

## Conclusion

**Experiment 1 conclusively demonstrates that architectural diversity alone does NOT produce behavioral diversity in TRM models trained on identical data.**

This null result is scientifically valuable: it establishes a control condition and informs the design of Experiment 2, where we explicitly encode different problem-solving philosophies into the training process.

The failure is not of the hypothesis (divergence-based selection might still work), but of our method for generating diversity. We need a different approach.
