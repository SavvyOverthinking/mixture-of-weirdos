# Phase 3b: Information Asymmetry Implementation Design

## Goal
Create genuine behavioral diversity by training models on different subsets of information, forcing them to develop complementary expertise.

## The Challenge with Knights/Knaves
**Problem**: In Knights/Knaves puzzles, you typically need ALL character statements to solve correctly. If a model only sees partial information, it will just fail.

**Solution**: Information asymmetry through TRAINING DISTRIBUTION, not INPUT MASKING.

## Proposed Approach: Difficulty-Based Information Asymmetry

### Core Idea
Train each model on puzzles that emphasize different complexity dimensions:

**Model 1: Simple Puzzles Specialist**
- Training: Puzzles with 2-3 characters only
- Expertise: Direct logical chains, simple contradictions
- Strategy: Quick pattern matching

**Model 2: Complex Puzzles Specialist**  
- Training: Puzzles with 4-5 characters
- Expertise: Multi-step reasoning, complex dependencies
- Strategy: Deep logical analysis

**Model 3: Self-Reference Specialist**
- Training: Puzzles with high self-referential statements
  - E.g., "A says: B is a knave who says C is a knight"
- Expertise: Recursive reasoning
- Strategy: Track nested truth values

**Model 4: Contradiction Specialist**
- Training: Puzzles requiring proof by contradiction
- Expertise: Identifying impossible configurations
- Strategy: Elimination reasoning

**Model 5: Generalist (Control)**
- Training: Full training set (all puzzle types)
- Expertise: Balanced
- Strategy: Average across all types

### Implementation

```python
class InformationAsymmetryDataLoader:
    """Create specialized training sets for each model."""
    
    def create_specialist_dataset(self, full_dataset, specialty):
        """Filter dataset by specialty."""
        
        if specialty == 'simple':
            # Only 2-3 character puzzles
            return [p for p in full_dataset if p['num_characters'] <= 3]
        
        elif specialty == 'complex':
            # Only 4-5 character puzzles
            return [p for p in full_dataset if p['num_characters'] >= 4]
        
        elif specialty == 'self_reference':
            # High nested statement depth
            return [p for p in full_dataset if p['nesting_depth'] >= 2]
        
        elif specialty == 'contradiction':
            # Requires proof by contradiction
            return [p for p in full_dataset if p['requires_contradiction']]
        
        elif specialty == 'generalist':
            # Full dataset
            return full_dataset
```

### Expected Outcome

**On test set (mixed complexity)**:
- Simple specialist: High accuracy on easy puzzles, lower on hard
- Complex specialist: High accuracy on hard puzzles, maybe lower on easy
- Self-reference specialist: Excels at nested reasoning
- Contradiction specialist: Excels at elimination problems
- Generalist: Balanced performance

**Divergence mechanism**:
- Different training distributions → different learned heuristics
- Each model develops expertise in its domain
- On mixed test set, they make different errors
- Weirdest selection can exploit complementary strengths

### Success Criteria

✅ **Minimal success**: 
- Divergence > 0 on at least 25% of test puzzles
- Each specialist performs best on its specialty

✅ **Full success**:
- Divergence > 0.5 average
- Weirdest selection beats consensus on hard cases
- Clear complementarity: specialists solve different subsets

## Alternative: Data Subsampling Asymmetry

If puzzle metadata isn't available for filtering, use simpler approach:

**Model 1**: Random 70% of training data (seed=1)  
**Model 2**: Random 70% of training data (seed=2)  
**Model 3**: Random 70% of training data (seed=3)  
**Model 4**: Random 70% of training data (seed=4)  
**Model 5**: Full 100% training data (control)

**Note**: This is WEAKER than specialty-based asymmetry, but easier to implement.

### Implementation

```python
def create_subsampled_dataset(full_dataset, fraction=0.7, seed=42):
    """Create random subsample of dataset."""
    np.random.seed(seed)
    indices = np.random.choice(
        len(full_dataset), 
        size=int(len(full_dataset) * fraction), 
        replace=False
    )
    return [full_dataset[i] for i in indices]
```

## Training Procedure

```bash
# Train each specialist
python pretrain.py arch=trm_lateral dataset.specialty=simple +run_name=simple_specialist
python pretrain.py arch=trm_lateral dataset.specialty=complex +run_name=complex_specialist
python pretrain.py arch=trm_lateral dataset.specialty=self_reference +run_name=selfreference_specialist
python pretrain.py arch=trm_lateral dataset.specialty=contradiction +run_name=contradiction_specialist
python pretrain.py arch=trm_lateral dataset.specialty=generalist +run_name=generalist
```

## Evaluation

```python
# Test on full mixed dataset
for puzzle in test_set:
    predictions = {
        'simple': simple_specialist.predict(puzzle),
        'complex': complex_specialist.predict(puzzle),
        'selfreference': selfreference_specialist.predict(puzzle),
        'contradiction': contradiction_specialist.predict(puzzle),
        'generalist': generalist.predict(puzzle)
    }
    
    # Calculate divergence
    divergence = calculate_divergence(predictions)
    
    # Test weirdest selection
    weirdest_model = max(divergence, key=divergence.get)
    weirdest_prediction = predictions[weirdest_model]
    
    consensus_prediction = majority_vote(predictions)
    
    # Track accuracy
    if weirdest_prediction == ground_truth:
        weirdest_correct += 1
    if consensus_prediction == ground_truth:
        consensus_correct += 1
```

## Expected Timeline

**Week 1**:
- Day 1-2: Implement dataset filtering by specialty
- Day 3-7: Train 5 specialist models (parallel)
- Day 8: Evaluate and analyze

## Fallback Plan

If puzzle metadata isn't rich enough for specialization:
1. Fall back to data subsampling approach
2. Or proceed directly to Representation Diversity (Phase 3c)

## Success Metrics

- **Divergence**: >0.0 on 25%+ of puzzles (minimum), >0.5 average (ideal)
- **Complementarity**: Each specialist excels on its domain
- **Weirdest selection**: Beats consensus on hard cases (p < 0.05)
- **Mechanism clarity**: Can explain WHY models diverged on each puzzle

---

**Status**: Design complete. Ready to implement after Phase 3a diagnostics.
