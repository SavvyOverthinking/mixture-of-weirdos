# Mixture of Weirdos 🤖🎭

**Can selecting the most divergent solution from an ensemble outperform consensus when the consensus is wrong?**

A rigorous investigation into whether "weirdness" (divergence from consensus) correlates with correctness in AI reasoning systems.

---

## 🎯 The Core Hypothesis

Traditional ensemble methods use **majority voting** (wisdom of crowds). But what if the outlier—the model that disagrees most—is actually correct when everyone else is wrong?

**Mixture of Weirdos** proposes:
- Train diverse models with different reasoning strategies
- Calculate which solution is most divergent from consensus  
- Test if the "weirdest" solution beats consensus on hard cases

This could enable AI systems to:
- Find novel solutions that uniform thinking misses
- Break out of consensus failure modes
- Leverage cognitive diversity, not just majority vote

---

## 📊 Current Status

| Experiment | Status | Key Finding |
|------------|--------|-------------|
| **Experiment 1** | ✅ Complete | Architectural diversity (TRM variants) → 0.0 divergence |
| **Experiment 2** | ✅ Complete | Philosophical diversity (TRM variants) → 0.0 divergence |
| **Critical Discovery** | ✅ Complete | TRM models broken - all collapsed to 32.7% baseline |
| **Transformer Baseline** | ✅ Complete | Proves task IS learnable (51.3% accuracy) |
| **Phase 3c** | 🔄 In Progress | Representational diversity (Transformer + GNN + other) |

---

## 🔬 Experiments

### Experiment 1: Architectural Diversity (Control)
**Approach**: Train 5 TRM variants with different architectures
- Conservative (2 layers, 256 hidden, 4 cycles)
- Deep (4 layers, 256 hidden, 4 cycles)
- Fast (2 layers, 128 hidden, 2 cycles)
- Exploratory (2 layers, 256 hidden, 8 cycles)
- Wide (2 layers, 768 hidden, 4 cycles)

**Result**: 
- ❌ **0.0 divergence** across 300 test puzzles
- All models converged to identical behavior (32.7% accuracy)
- **Lesson**: Passive architectural differences insufficient

📄 [Full Analysis](docs/EXPERIMENT_1.md)

---

### Experiment 2: Philosophical Diversity
**Approach**: Encode different problem-solving strategies into training
- **Lateral Thinker** - Explores unexpected solutions (2-10 cycles)
- **Deep Analyzer** - Follows logic deeply (6 cycles, 3 layers)
- **Assumption Challenger** - Questions conclusions (3 H_cycles)
- **Systematic Decomposer** - Divide and conquer (768 hidden)
- **Fast Pattern Matcher** - Quick intuition (2-4 cycles)

**Result**:
- ❌ **0.0 divergence** across 300 test puzzles
- All models converged to identical behavior (32.7% accuracy)
- **Lesson**: Philosophical constraints alone insufficient

📄 [Full Analysis](docs/EXPERIMENT_2.md)

---

### Critical Discovery: The TRM Problem (October 16, 2025)

**Finding**: Both Experiments 1 & 2 failed not due to insufficient diversity, but because **all TRM models were broken**.

**Evidence**:
- All 10 models (5 in Exp 1, 5 in Exp 2) converged to 32.7% accuracy
- 32.7% = frequency of "all False" in ground truth
- Models learned: "always predict False" - a degenerate solution
- This is WORSE than random (50% for binary classification)

**Validation**: Trained standard Transformer baseline
- Result: **51.3% test accuracy** in 3 epochs
- Proves Knights/Knaves IS learnable with proper architecture

📄 [Transformer Baseline Report](TinyRecursiveModels/results/transformer_baseline/decision_report.txt)

---

### Phase 3c: Representational Diversity
**Status**: 🔄 In Progress (Started October 16, 2025)

**New Approach**: Test diversity across fundamentally different architectures
- ✅ **Transformer** (sequence reasoning) - 51.3% accuracy
- 🔄 **GNN** (graph reasoning) - In development
- 🔄 **Third architecture** - TBD

**Hypothesis**: Different inductive biases → complementary solutions → ensemble wins

📄 [Phase 3c Full Plan](PHASE_3C_PLAN.md)

---

## 💡 Key Insights

### What We've Learned (So Far)

**The Convergence Problem**:
> In supervised learning with identical data and objectives, passive structural differences—whether architectural or philosophical—are insufficient to produce behavioral diversity. Optimization convergence dominates configuration.

**Both experiments showed**:
- Same training data + same loss function → same solution
- Architectural variety doesn't overcome optimization landscape
- All paths lead to the same local minimum (32.7% accuracy)

**This is valuable knowledge**:
- Most research hides null results
- We're documenting that structural diversity ≠ behavioral diversity
- Informs design of systems requiring genuine cognitive diversity

### Why This Matters

For **Mixture of Weirdos** to work, we need:
1. ✅ Multiple models (we have this)
2. ❌ **Behavioral diversity** (we don't have this yet)
3. ❓ Selection mechanism (can't test until #2 works)

**Next**: Experiment 3 must implement **active diversity mechanisms** that force models to find different solutions.

---

## 🛠️ Technical Details

### Dataset
- **Task**: Knights and Knaves logic puzzles
- **Train**: 18,000 puzzles
- **Test**: 300 puzzles
- **Format**: Determine if characters are Knights (truth-tellers) or Knaves (liars)

### Models
- **Architecture**: Tiny Recursive Model (TRM) with Adaptive Computation Time
- **Training**: 500 epochs per model
- **Framework**: PyTorch with custom recursive reasoning

### Evaluation Metrics
- **Divergence**: Hamming distance between model predictions
- **Consensus**: Majority vote across ensemble
- **Weirdest**: Most divergent prediction from ensemble
- **Success Criteria**: Cases where weirdest correct but consensus wrong

---

## 🚀 Reproduction

### Quick Start

```bash
# Clone the repository
git clone https://github.com/SavvyOverthinking/mixture-of-weirdos.git
cd mixture-of-weirdos

# Set up environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# Generate puzzle dataset
python puzzle_generator.py

# Train models (Experiment 2 example)
cd TinyRecursiveModels
.\train_philosophical.bat  # Windows
# or: ./train_philosophical.sh  # Linux/Mac

# Evaluate
python evaluate_philosophical.py
```

### Full Documentation
See [QUICKSTART.md](QUICKSTART.md) for detailed setup instructions.

---

## 📈 Results Summary

### Experiment 1 (Architectural Diversity)
```
Average divergence: 0.000
Consensus accuracy: 32.7%
Weirdest accuracy:  32.7%
Individual models:  32.7% (all 5)

Cases where weirdest beats consensus: 0
```

### Experiment 2 (Philosophical Diversity)
```
Average divergence: 0.000
Puzzles with divergence: 0 (0.0%)
Consensus accuracy: 32.7%
Weirdest accuracy:  32.7%
Individual models:  32.7% (all 5)

Cases where weirdest beats consensus: 0
```

**Initial Conclusion**: Both approaches failed to create behavioral diversity.

### Critical Discovery (October 16, 2025)
```
TRM Problem: All models collapsed to degenerate solution
- Learned: "always predict False"
- Accuracy: 32.7% (minority class baseline)
- This is worse than random guessing

Transformer Baseline Validation:
- Architecture: 4-layer Transformer (3.9M params)
- Training: 18 epochs with early stopping
- Best accuracy: 51.3% (epoch 3)
- Baselines beaten:
  * Random uniform: 12.5%
  * Majority class: 32.7%
  * TRM models: 32.7%

Conclusion: Task IS learnable. TRM configuration was broken.
```

**Revised Understanding**: Experiments 1 & 2 weren't testing diversity - they were testing broken models. Phase 3c will test representational diversity with working architectures.

---

## 🎓 Scientific Value

### Why Document Null Results?

Most ML research only publishes positive results. We're documenting the full journey:

1. **Hypothesis**: Can divergence-selection beat consensus?
2. **Test 1**: Architectural diversity → Failed (0.0 divergence)
3. **Test 2**: Philosophical diversity → Failed (0.0 divergence)
4. **Learning**: Need active diversity mechanisms
5. **Test 3**: [Next iteration based on learnings]

**This is how science actually works**: iteration, null results, and refinement.

### Implications

**For Ensemble Learning**:
- Training multiple models on same data doesn't guarantee diversity
- Need explicit diversity mechanisms (different data, objectives, or penalties)

**For AI Safety**:
- Redundancy ≠ diversity
- Multiple models can share failure modes
- Consensus can be confidently wrong

**For Cognitive Diversity Research**:
- Structural variety insufficient for behavioral variety
- Active interventions required
- Validates need for explicit diversity in multi-agent systems

---

## 🔮 Future Directions

Based on Experiments 1 & 2, promising approaches for Experiment 3:

### Training-Time Diversity
- **Different data subsets**: Each model sees different examples
- **Diversity loss**: Penalize agreement explicitly
- **Different objectives**: Optimize for different goals
- **Adversarial training**: Reward correct + divergent

### Inference-Time Diversity (Fastest to Test)
- **Temperature sampling**: Same model, different sampling strategies
- **Prompt perturbations**: Add noise to inputs
- **Decoding strategies**: Top-k, top-p, beam search variations

### Multi-Modal Ensembles
- Combine fundamentally different architectures (TRM + Transformer + MLP)
- Different inductive biases may naturally diverge

---

## 📚 Documentation

- [Experiment 1: Architectural Diversity](docs/EXPERIMENT_1.md)
- [Experiment 2: Philosophical Diversity](docs/EXPERIMENT_2.md)
- [Quick Start Guide](QUICKSTART.md)
- [Results Data](results/)

---

## 🤝 Contributing

This is open research. Contributions welcome:
- Alternative diversity mechanisms
- Different tasks/datasets
- Theoretical analysis
- Replication studies

---

## 📜 License

MIT License - see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- **TinyRecursiveModels**: Base architecture from [original repository]
- **Dataset**: Knights and Knaves logic puzzles
- **Inspiration**: Mixture of Experts, ensemble learning, and cognitive diversity research

---

## 📧 Contact

Questions? Ideas for Experiment 3? Open an issue or reach out!

---

**Current Status**: Two experiments complete, both null results. Preparing Experiment 3 with active diversity mechanisms based on learnings. This is the messy, honest reality of research. 🔬
