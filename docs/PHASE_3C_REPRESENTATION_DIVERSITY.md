# Phase 3c: Representation Diversity Implementation Design

## Goal
Create behavioral diversity by encoding the SAME puzzles in fundamentally different representations, forcing models to learn different feature hierarchies and solution strategies.

## Core Hypothesis
When models see the same problem through different representational lenses, they discover different viable solution paths. The diversity isn't noise—it reflects problem-space structure that only becomes visible under certain framings.

**This is closest to the "novel thinking" vision**: Different representations → different perspectives → genuinely different reasoning.

## Three Representation Approaches

### 1. Logic/Propositional Representation (Current Baseline)

**Encoding**: Sequential token sequences with logical operators

Example puzzle:
```
A says: B is a knight
B says: A is a knave
```

**Current encoding** (token sequence):
```
[A, says, :, B, is, knight, ., B, says, :, A, is, knave, .]
```

**What model learns**:
- Sequential pattern matching
- Token co-occurrence relationships  
- Left-to-right processing

**Strengths**: Natural language-like, easy to train
**Weaknesses**: May miss global structure, processes linearly

---

### 2. Graph/Constraint Representation

**Encoding**: Nodes (characters) + Edges (relationships) + Constraints

Same puzzle as graph:
```
Nodes: [A, B]
Edges: [
  (A, B, "claims_knight"),
  (B, A, "claims_knave")
]
Constraints: [
  IF knight(A) THEN knight(B),
  IF knight(B) THEN knave(A)
]
```

**As input tensor**:
```python
# Adjacency matrix with edge types
adj_matrix[A, B] = CLAIMS_KNIGHT  # A→B edge
adj_matrix[B, A] = CLAIMS_KNAVE   # B→A edge

# Node features
node_features[A] = [unknown_status]
node_features[B] = [unknown_status]
```

**What model learns**:
- Graph traversal patterns
- Bidirectional constraint propagation
- Global consistency checking

**Strengths**: Captures relational structure explicitly
**Weaknesses**: Requires graph neural network, more complex

---

### 3. Symbolic/Formal Logic Representation

**Encoding**: First-order logic statements

Same puzzle as formal logic:
```
∀x: Knight(x) → TruthTeller(x)
∀x: Knave(x) → Liar(x)

Statement_1: Says(A, Knight(B))
Statement_2: Says(B, Knave(A))

Goal: Solve(Knight(A), Knight(B))
```

**As input tensor**:
```python
# Logical operators as tokens
[FORALL, x, IMPLIES, Knight(x), TruthTeller(x),
 Says, A, Knight, B,
 Says, B, Knave, A,
 SOLVE, Knight(A), Knight(B)]
```

**What model learns**:
- Formal inference rules
- Quantifier handling
- Logical consistency checking

**Strengths**: Mathematically rigorous, interpretable
**Weaknesses**: Requires more complex vocabulary, harder to train

---

### 4. Narrative/Story Representation

**Encoding**: Natural language story format

Same puzzle as narrative:
```
"In a land of knights and knaves, there are two people: A and B.
A makes a claim about B, saying that B is a knight who always tells the truth.
Meanwhile, B makes a claim about A, saying that A is a knave who always lies.
Who is the knight and who is the knave?"
```

**As input tensor**:
```python
# Tokenized narrative
[In, a, land, of, knights, and, knaves, comma, there, are, ...]
```

**What model learns**:
- Narrative context understanding
- Character tracking through pronouns
- Story-based reasoning

**Strengths**: Rich context, human-like understanding
**Weaknesses**: Verbose, may be harder to train

---

## Implementation Strategy

### Phase 1: Start with 2 Representations (Fastest)

**Representation A: Sequential (Current)**
- Already implemented
- Use existing trained model as baseline

**Representation B: Graph**
- Implement graph encoding
- Train graph neural network (GNN) on same puzzles
- Compare error patterns

**Why start here**: Simplest to implement, most likely to show effect

### Phase 2: Add 3rd Representation if Phase 1 works

**Representation C**: Either Symbolic or Narrative (TBD based on results)

---

## Detailed Implementation: Graph Representation

### Input Encoding

```python
def encode_puzzle_as_graph(puzzle):
    """Convert Knights/Knaves puzzle to graph."""
    
    # Extract characters
    characters = puzzle['characters']  # ['A', 'B', 'C']
    statements = puzzle['statements']  # [("A says B is knight"), ...]
    
    # Create nodes (one per character)
    nodes = {char: idx for idx, char in enumerate(characters)}
    num_nodes = len(characters)
    
    # Create adjacency matrix with edge types
    edge_types = {
        'claims_knight': 1,
        'claims_knave': 2,
        'claims_self_knight': 3,
        'claims_self_knave': 4
    }
    
    adj_matrix = np.zeros((num_nodes, num_nodes, len(edge_types)))
    
    # Parse statements into edges
    for statement in statements:
        speaker, claim = parse_statement(statement)
        speaker_idx = nodes[speaker]
        
        if "is a knight" in claim:
            target = extract_target(claim)
            target_idx = nodes[target]
            adj_matrix[speaker_idx, target_idx, edge_types['claims_knight']] = 1
        
        elif "is a knave" in claim:
            target = extract_target(claim)
            target_idx = nodes[target]
            adj_matrix[speaker_idx, target_idx, edge_types['claims_knave']] = 1
    
    # Node features (initially unknown status)
    node_features = np.zeros((num_nodes, 3))  # [unknown, knight, knave]
    node_features[:, 0] = 1  # All start as unknown
    
    return {
        'adjacency': adj_matrix,
        'node_features': node_features,
        'num_nodes': num_nodes,
        'node_mapping': nodes
    }
```

### Model Architecture

```python
class GraphKnightsKnavesModel(nn.Module):
    """GNN for solving Knights/Knaves puzzles."""
    
    def __init__(self, hidden_dim=256, num_layers=3):
        super().__init__()
        
        # Node feature encoder
        self.node_encoder = nn.Linear(3, hidden_dim)
        
        # Graph convolution layers
        self.graph_layers = nn.ModuleList([
            GraphConvLayer(hidden_dim, hidden_dim)
            for _ in range(num_layers)
        ])
        
        # Output predictor (per node)
        self.output_head = nn.Linear(hidden_dim, 2)  # [knight, knave]
    
    def forward(self, graph_batch):
        # Encode node features
        x = self.node_encoder(graph_batch['node_features'])
        
        # Graph convolutions
        for layer in self.graph_layers:
            x = layer(x, graph_batch['adjacency'])
            x = F.relu(x)
        
        # Predict per node
        logits = self.output_head(x)  # [num_nodes, 2]
        
        return logits

class GraphConvLayer(nn.Module):
    """Graph convolution with edge types."""
    
    def forward(self, node_features, adjacency):
        # Message passing along each edge type
        messages = []
        for edge_type in range(adjacency.shape[-1]):
            edge_adj = adjacency[:, :, edge_type]
            message = torch.matmul(edge_adj, node_features)
            messages.append(message)
        
        # Aggregate messages
        aggregated = torch.stack(messages).sum(dim=0)
        
        # Update node features
        updated = node_features + aggregated
        
        return updated
```

### Training

```python
# Train both representations on SAME puzzles
for epoch in range(num_epochs):
    for puzzle in train_set:
        # Sequential representation
        seq_input = encode_sequential(puzzle)
        seq_pred = sequential_model(seq_input)
        seq_loss = criterion(seq_pred, puzzle['target'])
        
        # Graph representation  
        graph_input = encode_puzzle_as_graph(puzzle)
        graph_pred = graph_model(graph_input)
        graph_loss = criterion(graph_pred, puzzle['target'])
        
        # Update models independently
        seq_loss.backward()
        seq_optimizer.step()
        
        graph_loss.backward()
        graph_optimizer.step()
```

---

## Expected Outcomes

### Hypothesis Predictions

1. **Similar accuracy**: Both models should solve ~similar % of puzzles (both are learning the task)

2. **Different error patterns**: 
   - Sequential model: May fail on puzzles requiring global consistency
   - Graph model: May fail on puzzles requiring sequential reasoning

3. **Divergence on hard cases**:
   - Puzzles with complex dependencies → graph model excels
   - Puzzles with long narrative chains → sequential model excels

4. **Weirdest beats consensus**:
   - On cases where both models agree but are wrong
   - The "weirdest" (most divergent) is more likely correct
   - Suggests: disagreement = access to complementary solution paths

### Evaluation

```python
for puzzle in test_set:
    # Get predictions from both representations
    seq_pred = sequential_model(encode_sequential(puzzle))
    graph_pred = graph_model(encode_puzzle_as_graph(puzzle))
    
    # Calculate divergence
    divergence = hamming_distance(seq_pred, graph_pred)
    
    # Track accuracy
    seq_correct = (seq_pred == ground_truth)
    graph_correct = (graph_pred == ground_truth)
    
    # Weirdest selection
    if divergence > 0:
        # On divergent cases, which is right?
        if seq_correct and not graph_correct:
            sequential_wins += 1
        elif graph_correct and not seq_correct:
            graph_wins += 1
    
    # Consensus
    consensus = majority_vote([seq_pred, graph_pred])
    consensus_correct = (consensus == ground_truth)
    
    # Weirdest (when divergence exists)
    if divergence > 0:
        divergence_scores = {
            'seq': divergence,
            'graph': divergence
        }
        weirdest = 'seq' if seq_pred != consensus else 'graph'
        weirdest_correct = (predictions[weirdest] == ground_truth)
```

---

## Why This is Publication-Ready

### Clear Mechanism
**Reframing/Problem Decomposition**: Different representations expose different problem structure

### Testable Predictions
- Sequential vs graph have different error profiles ✓
- Divergence correlates with problem complexity ✓
- Weirdest selection exploits complementarity ✓

### Novel Insight
Shows that ensemble diversity can come from **representational variety**, not just data/architecture differences

### Broader Implications
- Multi-representation AI systems
- Cognitive diversity in problem-solving
- Limits of single-representation approaches

---

## Implementation Timeline

**Week 1**:
- Day 1-2: Implement graph encoding function
- Day 3-4: Implement graph neural network model
- Day 5-7: Train graph model on same puzzles as sequential

**Week 2**:
- Day 1-2: Evaluate both models on test set
- Day 3-4: Analyze error patterns and divergence
- Day 5: Test weirdest-selection mechanism

**Total**: 2 weeks from start to results

---

## Success Criteria

✅ **Minimal success**:
- Divergence > 0 on 25%+ of test puzzles
- Each representation excels on different subset

✅ **Full success**:
- Divergence > 0.5 average
- Clear complementarity (seq good at X, graph good at Y)
- Weirdest beats consensus on hard cases (p < 0.05)
- Error analysis shows WHY representations diverge

❌ **Failure**:
- Both models converge to identical predictions (divergence = 0)
- Suggests: task too simple or representations too similar

---

## Fallback: Simpler Representation Variants

If graph implementation is too complex, start with simpler variants:

**Variant 1: Reversed Sequential**
- Same architecture, but input puzzle backwards
- Tests if processing direction matters

**Variant 2: Shuffled Sequential**
- Randomize statement order during training
- Tests if order dependence matters

These are weaker but faster to implement.

---

**Status**: Design complete. Prioritize this OVER information asymmetry if you want the "novel thinking" framing.
