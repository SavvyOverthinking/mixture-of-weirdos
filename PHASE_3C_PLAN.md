# Phase 3c: Representational Diversity

**Status**: Ready to Execute  
**Start Date**: October 16, 2025  
**Expected Duration**: 2 weeks  

---

## 🎯 Core Hypothesis

**Can models with different representational architectures (Transformer, GNN, etc.) produce complementary solutions that ensemble better than consensus?**

Unlike Experiments 1 & 2 (same architecture with parameter tweaks), Phase 3c tests **fundamentally different inductive biases**:
- Transformer: sequence reasoning
- GNN: graph reasoning  
- [Third architecture]: [different approach]

---

## 📊 Critical Discovery (October 16, 2025)

### The TRM Problem

**Experiments 1 & 2 weren't testing diversity - they were testing broken models.**

All models (5 in Exp 1, 5 in Exp 2) collapsed to **32.7% accuracy** by predicting "all False" for every puzzle. This is the minority class baseline - they learned to do worse than random!

**Root cause**: TRM architecture failed to learn Knights/Knaves reasoning.

### Transformer Baseline Validation

To verify the task was learnable, we trained a standard Transformer:

```
Architecture: 4-layer Transformer (3.9M parameters)
Training: 18 epochs with early stopping
Result: 51.3% test accuracy (epoch 3)

Baselines:
- Random (uniform): 12.5% (1/8 classes)
- Majority class: 32.7% (predict "all False")
- Transformer: 51.3% ✓
```

**Conclusion**: Knights/Knaves IS learnable. The task representation is fine. TRM configuration was the issue.

---

## 🔬 Phase 3c Approach

### Why Representational Diversity?

**Knights/Knaves has graph structure**:
```
A says: B is a knight
B says: A is a liar  
C says: A is a knight
```

This is naturally a **graph reasoning problem**. Different architectures will:
1. **Transformer** (sequence) - Learns sequential patterns, positional relationships
2. **GNN** (graph) - Learns node relationships, message passing
3. **[Third Option]** - Different inductive bias entirely

Each should find different partial solutions → ensemble wins.

### Expected Outcomes

If representational diversity works:
- Individual models: 45-65% accuracy (each finds partial solutions)
- Non-zero divergence: Models disagree on specific puzzles
- Ensemble (majority vote): 60-75% accuracy
- **Weirdest selection**: Potentially beats ensemble on hard cases

If it doesn't work:
- Models still converge to similar solutions despite different architectures
- Back to drawing board on what creates true diversity

---

## 🛠️ Implementation Plan

### Phase 3c.1: Build Baselines (Week 1)

**Transformer Baseline** ✓ (Complete)
- Architecture: 4-layer Transformer, 256 embed_dim, 8 heads
- Result: 51.3% accuracy
- Status: Trained, checkpointed, ready to use

**GNN Baseline** (In Progress)
- Architecture: Graph Neural Network with message passing
- Input encoding: Convert sequences to graph structure
  - Nodes: Characters (A, B, C)
  - Edges: "X says Y is..." statements
  - Node features: Embedded statements
- Goal: 45-60% accuracy

**Third Architecture** (TBD)
Options:
1. **Rule-Based Reasoning System** - Explicit logical inference
2. **Memory Network** - Attention-based reasoning over statements
3. **Simple MLP** - Pure feedforward (different from recursive/sequential)

### Phase 3c.2: Ensemble Testing (Week 2)

**Metrics to Track**:
- Individual accuracy: Does each model learn something?
- Divergence: Do models disagree on specific puzzles?
- Consensus accuracy: How well does majority vote work?
- Weirdest accuracy: Can outlier selection win?

**Success Criteria**:
- ✓ At least 45% individual accuracy (proving learning)
- ✓ Non-zero divergence (proving diversity)
- ✓ Ensemble beats best individual by 5-10%
- ✓ Cases where weirdest correct when consensus wrong

**Interesting but not required**:
- Weirdest beats consensus overall

---

## 📈 Expected Results

### Optimistic Scenario
```
Transformer:      51.3%
GNN:              55.0% (better at graph structure)
Third Model:      48.0%

Divergence:       0.15-0.25 (meaningful disagreement)
Consensus:        62-68% (ensemble improvement)
Weirdest:         58-65% (finds hard cases)

Cases where weirdest beats consensus: 10-30
```

### Realistic Scenario
```
Transformer:      51.3%
GNN:              48-52%
Third Model:      45-50%

Divergence:       0.05-0.15 (some disagreement)
Consensus:        55-60% (modest improvement)
Weirdest:         50-55% (rarely wins)

Cases where weirdest beats consensus: 0-10
```

### Failure Scenario
```
All models:       48-52% (converge to similar heuristics)
Divergence:       0.0-0.05 (minimal disagreement)
Consensus:        Same as best individual
Weirdest:         Same as consensus

Conclusion: Even different architectures converge
→ Need adversarial training or explicit diversity loss
```

---

## 🧪 Technical Details

### Data
- **Train**: 18,000 Knights/Knaves puzzles
- **Test**: 300 puzzles
- **Format**: Each puzzle has 3 characters, determine True/False for each
- **Classes**: 8 possible solutions (2^3)

### Training Configuration
All models trained to convergence or early stopping:
- Batch size: 32
- Learning rate: 0.001 (AdamW)
- Early stopping: 15 epochs patience
- Hardware: Single 4090 GPU (~2-3 hours per model)

### Graph Encoding (for GNN)
```
Input sequence: [A says B is knight] [B says A is liar] ...

Convert to graph:
Nodes: {A, B, C}
Edges: 
  - A → B (statement: "B is knight")
  - B → A (statement: "A is liar")
  
Node features: Embed the statement content
Edge features: Statement type (knight/knave claim)

GNN: Message passing to aggregate evidence → classify each node
```

---

## 🎯 Next Steps

### Immediate (This Week)
1. ✓ Document Transformer baseline results
2. 🔄 Design GNN architecture for Knights/Knaves
3. 🔄 Implement graph data loader
4. 🔄 Train GNN baseline
5. 🔄 Choose third architecture

### Week 2
6. Train third model
7. Implement ensemble evaluation
8. Calculate divergence metrics
9. Test weirdest selection
10. Document results

### Deliverables
- Working GNN implementation
- Ensemble evaluation code
- Full results comparison
- Decision: Does representational diversity work?

---

## 🔮 What This Tells Us

**If Phase 3c succeeds** (ensemble beats individuals):
- Different architectures CAN create useful diversity
- Mixture of Weirdos is viable with representational diversity
- Next: Test if weirdest selection specifically helps on hard cases

**If Phase 3c fails** (models converge anyway):
- Even fundamental architectural differences insufficient
- Need explicit diversity mechanisms:
  - Different training data
  - Adversarial objectives  
  - Diversity loss functions
  - Different reward structures

**Either way, we learn something valuable about creating genuine diversity in AI systems.**

---

## 📚 Background Context

### Why We're Here

**Experiment 1**: Architectural diversity within TRM → 0.0 divergence, all failed  
**Experiment 2**: Philosophical diversity within TRM → 0.0 divergence, all failed  
**Discovery**: TRM was broken, not just underperforming  
**Validation**: Transformer proves task is learnable (51.3%)  
**Phase 3c**: Test if *representational* diversity (completely different architectures) succeeds where parameter diversity failed

### The Original MoW Hypothesis

Can we select the model that disagrees most with consensus and have it be correct more often than consensus? 

**To test this, we need**:
1. Models that learn the task (51.3% ✓)
2. Models that disagree (TBD - testing now)
3. Selection mechanism (can test once #2 works)

Phase 3c focuses on achieving #2 through representational diversity.

---

## ✅ Success Metrics

**Minimum Viable Success**:
- All models learn (>45% accuracy)
- Models disagree (divergence >0.05)
- Ensemble improves on best individual

**Strong Success**:
- Meaningful divergence (>0.15)
- Ensemble beats best by 10%+
- Some cases where weirdest beats consensus

**Extraordinary Success**:
- Weirdest selection systematically identifies hard cases
- Ensemble reaches 70%+ accuracy
- Clear evidence that different architectures find complementary solutions

---

**Last Updated**: October 16, 2025  
**Status**: Transformer baseline complete (51.3%). Ready to build GNN and third model.
