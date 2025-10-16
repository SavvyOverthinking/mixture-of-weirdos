# Experiment 1 Results Summary

**Date:** October 15, 2025  
**Experiment:** Architectural Diversity (Control)  
**Status:** ✅ Complete

## Quick Stats

- **Models Trained:** 5 (conservative, deep, fast, exploratory, wide)
- **Test Examples:** 300
- **Divergence:** 0.000 (no behavioral diversity)
- **Accuracy:** 32.7% (all models identical)

## Key Finding

**Null Result: Architectural diversity alone does NOT produce behavioral diversity.**

All 5 models produced identical predictions on all 300 test cases despite:
- Different architectures (2-4 layers, 128-768 hidden size)
- Different recursive cycle limits (2-8 cycles)
- Different random seeds

## Files

- `mixture_of_weirdos_results.json` - Full evaluation results
- See `../docs/EXPERIMENT_1.md` for detailed analysis

## What We Learned

Training convergence overwhelms architectural differences when:
- Using identical training data
- Optimizing identical loss functions
- Training for similar durations

**Implication:** Need to modify the TRAINING PROCESS to create diversity, not just model architecture.

## Next Steps

→ Experiment 2: Philosophical Diversity  
Train models with different problem-solving strategies encoded into the training process.
