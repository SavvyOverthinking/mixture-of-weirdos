# Experiment 2 Results: Philosophical Diversity

## Executive Summary

**Result**: Complete null result - 0.0 divergence despite philosophical training constraints.

All 5 models trained with different "thinking styles" converged to identical predictions with 32.7% accuracy.

## Models Trained

| Model | Philosophy | Architecture | Training Speed |
|-------|-----------|--------------|----------------|
| Lateral Thinker | Explore unexpected paths | 2 layers, 256 hidden, 2-10 cycles | 1.86 it/s |
| Deep Analyzer | Follow logic deeply | 3 layers, 256 hidden, 6 cycles | 2.0 it/s |
| Assumption Challenger | Question conclusions | 2 layers, 256 hidden, 3-9 cycles, 3 H_cycles | 1.47 it/s |
| Systematic Decomposer | Divide and conquer | 2 layers, 768 hidden, 3-6 cycles | 1.63 it/s |
| Fast Pattern Matcher | Quick intuition | 2 layers, 256 hidden, 2-4 cycles | 16.33 it/s |

## Results

```
Total test examples: 300
Puzzles with divergence: 0 (0.0%)
Average divergence: 0.000
Divergence std dev: 0.000

ACCURACY COMPARISON
-------------------
Consensus (majority vote): 32.7%
Weirdest (most divergent): 32.7%
Random baseline:           32.7%

Individual model accuracy:
  Lateral Thinker:          32.7%
  Deep Analyzer:            32.7%
  Assumption Challenger:    32.7%
  Systematic Decomposer:    32.7%
  Fast Pattern Matcher:     32.7%

KEY FINDINGS
------------
Cases where WEIRDEST correct, CONSENSUS wrong: 0
Cases where CONSENSUS correct, WEIRDEST wrong: 0
```

## Analysis

### Why It Failed
1. **Same optimization landscape** - Identical data and loss dominated
2. **Passive constraints** - Architectural limits didn't force different strategies  
3. **Convergent optimization** - All paths led to same local minimum

### What We Learned
- Philosophical framing alone is insufficient
- Structural variety ≠ behavioral variety
- Need active diversity mechanisms (different data, explicit diversity loss, etc.)

### Comparison to Experiment 1

| Metric | Experiment 1 | Experiment 2 |
|--------|--------------|--------------|
| Approach | Architectural diversity | Philosophical diversity |
| Divergence | 0.000 | 0.000 |
| Accuracy | 32.7% | 32.7% |
| Training Time | ~12 hours | ~47 minutes |
| Conclusion | Structure insufficient | Philosophy insufficient |

## Next Steps

Experiment 3 must implement **active diversity mechanisms**:
- Different training data subsets
- Explicit diversity loss terms
- Different objective functions
- Or inference-time diversity (temperature, sampling)

---

**Full data**: See `philosophical_results.json` for complete per-puzzle breakdown.

**Documentation**: See `../../docs/EXPERIMENT_2.md` for detailed analysis.
