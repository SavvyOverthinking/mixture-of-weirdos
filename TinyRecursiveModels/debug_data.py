"""Debug script to understand Knights/Knaves data structure"""
import numpy as np
from pathlib import Path

# Load train data
data_dir = Path("data/logic-puzzles/train")

inputs = np.load(data_dir / "all__inputs.npy")
labels = np.load(data_dir / "all__labels.npy")
puzzle_indices = np.load(data_dir / "all__puzzle_indices.npy")

print("="*80)
print("DATA STRUCTURE ANALYSIS")
print("="*80)
print(f"\nShapes:")
print(f"  inputs: {inputs.shape}")
print(f"  labels: {labels.shape}")
print(f"  puzzle_indices: {puzzle_indices.shape}")

print(f"\nPuzzle boundaries:")
print(f"  Number of puzzles: {len(puzzle_indices) - 1}")
print(f"  First 5 boundaries: {puzzle_indices[:5]}")

print(f"\nFirst puzzle (index 0):")
start_idx = puzzle_indices[0]
end_idx = puzzle_indices[1]
print(f"  Range: [{start_idx}:{end_idx}] (length={end_idx-start_idx})")
print(f"  Input tokens: {inputs[start_idx:end_idx]}")
print(f"  Label tokens: {labels[start_idx:end_idx]}")

print(f"\nUnique tokens in data:")
print(f"  Input tokens: {sorted(np.unique(inputs))}")
print(f"  Label tokens: {sorted(np.unique(labels))}")

print(f"\nLabel token frequencies:")
unique, counts = np.unique(labels, return_counts=True)
for token, count in zip(unique, counts):
    print(f"  Token {token}: {count:6d} ({count/len(labels)*100:5.1f}%)")

print(f"\nLooking for True/False labels in first 10 puzzles:")
for i in range(min(10, len(puzzle_indices) - 1)):
    start_idx = puzzle_indices[i]
    end_idx = puzzle_indices[i + 1]
    puzzle_labels = labels[start_idx:end_idx]
    
    # Find tokens 8 and 9
    has_8 = 8 in puzzle_labels
    has_9 = 9 in puzzle_labels
    positions_8 = np.where(puzzle_labels == 8)[0]
    positions_9 = np.where(puzzle_labels == 9)[0]
    
    print(f"  Puzzle {i}: len={end_idx-start_idx}, "
          f"has_8={has_8}, has_9={has_9}, "
          f"pos_8={list(positions_8)}, pos_9={list(positions_9)}")
    
    if i < 3:
        print(f"    Full labels: {puzzle_labels}")

print("\n" + "="*80)
