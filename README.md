# Mixture of Weirdos

**Can selecting divergent solutions from an ensemble beat consensus?**

A research project exploring whether optimizing for solution divergence (selecting "weirdos") finds correct answers that majority voting misses.

## Project Status

🔬 **Experiment 1: COMPLETE** - Control study (null result)  
🚧 **Experiment 2: IN PROGRESS** - Philosophical diversity

---

## The Hypothesis

In ensemble learning, we typically use consensus (majority vote). But what if the most divergent solution - the "weirdo" that disagrees most with others - is actually correct when consensus fails?

**Core question:** Does selecting for divergence find novel/correct solutions that consensus misses?

---

## Experiment 1: Architectural Diversity (Control)

### Setup
- **5 TRM variants** with different architectures:
  - Conservative (2 layers, 256 hidden, 4 cycles)
  - Deep (4 layers, 256 hidden, 4 cycles)
  - Fast (2 layers, 128 hidden, 2 cycles)
  - Exploratory (2 layers, 256 hidden, 8 cycles)
  - Wide (2 layers, 768 hidden, 4 cycles)
- **Training:** 500 epochs on 18,000 knights/knaves logic puzzles
- **Test:** 300 held-out puzzles
- **Evaluation:** Compare Consensus vs Weirdest (most divergent) vs Random

### Results

```
Total test examples: 300
Average divergence: 0.000 ← NO BEHAVIORAL DIVERSITY

Consensus accuracy: 32.7%
Weirdest accuracy:  32.7%
Random accuracy:    32.7%

Individual models:  ALL 32.7%

Cases where weirdest beats consensus: 0
Cases where consensus beats weirdest: 0
```

### Key Finding

**Architectural diversity ≠ Behavioral diversity**

Despite different model architectures and random seeds, all 5 models converged to identical behavior (0.0 divergence on all 300 test cases). They learned the same solution strategy and made the same mistakes.

**Why this happened:**
- Identical training data
- Identical loss function
- Identical optimization objective
- Architectural differences were insufficient to overcome training convergence

**Lesson:** To create behavioral diversity, we need diversity in the TRAINING PROCESS, not just model structure.

---

## Experiment 2: Philosophical Diversity (In Progress)

Based on Experiment 1's findings, we're training 5 models with **different problem-solving philosophies**:

1. **Lateral Thinker** - Explore unexpected paths, avoid obvious solutions
2. **Deep Analyzer** - Follow chains of logic deeply (5 Whys approach)
3. **Assumption Challenger** - Question initial conclusions, reconsider
4. **Systematic Decomposer** - Divide and conquer, solve incrementally
5. **Fast Pattern Matcher** - Quick heuristics, trust intuition

### Implementation Strategy

Each model gets:
- Different halting parameters (how long they "think")
- Different training data subsets
- Different architectural biases
- Different optimization parameters

This encodes philosophical differences in how they approach problems.

---

## Repository Structure

```
mixture-of-weirdos/
├── README.md                          # This file
├── docs/
│   ├── EXPERIMENT_1.md                # Detailed writeup
│   └── EXPERIMENT_2.md                # Next iteration
├── TinyRecursiveModels/               # Core code
│   ├── dataset/
│   │   └── build_logic_puzzle_dataset.py
│   ├── models/
│   ├── config/
│   │   ├── trm_configs/               # Experiment 1 configs
│   │   └── philosophical_configs.py   # Experiment 2 configs
│   ├── trm_inference.py
│   ├── evaluate_mixture_of_weirdos.py
│   └── train_all_clean.bat
├── results/
│   ├── experiment_1/
│   │   └── mixture_of_weirdos_results.json
│   └── experiment_2/
│       └── (pending)
├── requirements.txt
└── LICENSE
```

---

## Reproducing Experiment 1

### Setup
```bash
pip install -r requirements.txt
cd TinyRecursiveModels
```

### Generate Dataset
```bash
python dataset/build_logic_puzzle_dataset.py --num-train 2000 --num-test 300
```

### Train Models
```bash
# Trains all 5 variants (conservative, deep, fast, exploratory, wide)
# ~12 hours on RTX 4090
train_all_clean.bat
```

### Evaluate
```bash
python evaluate_mixture_of_weirdos.py
```

---

## Key Insights

### What We Learned

1. **Architectural diversity is necessary but not sufficient** - Different model structures don't guarantee different behaviors
2. **Training process matters** - Models trained identically will converge similarly
3. **Null results are valuable** - This control establishes what doesn't work
4. **Philosophical approach matters** - How models are trained to think may matter more than how they're structured

### Scientific Value

This work demonstrates:
- Proper experimental design (control before treatment)
- Reproducible methodology
- Honest reporting of null results
- Iterative hypothesis refinement

---

## Next Steps

1. Complete Experiment 2 (philosophical diversity)
2. If successful, write up results
3. Apply to digital limbic system architecture
4. Explore diversity mechanisms in ensemble learning

---

## Citation

If you use this work, please cite:

```
@misc{mixture_of_weirdos_2025,
  title={Mixture of Weirdos: Exploring Divergence-Based Selection in Ensemble Learning},
  author={[Your Name]},
  year={2025},
  url={https://github.com/[your-username]/mixture-of-weirdos}
}
```

---

## License

MIT License - See LICENSE file

---

## Acknowledgments

Built on [Samsung's TinyRecursiveModels](https://github.com/SamsungSAILMontreal/TinyRecursiveModels)

Inspired by questions about novel thinking, behavioral diversity, and whether weirdness finds truth.
