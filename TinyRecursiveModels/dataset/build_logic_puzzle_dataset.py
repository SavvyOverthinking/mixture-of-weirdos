"""
Logic Puzzle Dataset Builder for TRM - IMPROVED VERSION
Adapts Knights/Knaves puzzles to TRM's format with better data generation
"""

from typing import Optional
import os
import json
import numpy as np
import sys

from argdantic import ArgParser
from pydantic import BaseModel
from tqdm import tqdm

# Add parent directory to path to import our puzzle generator
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from puzzle_generator import generate_puzzles, LogicPuzzle

from common import PuzzleDatasetMetadata


cli = ArgParser()


class DataProcessConfig(BaseModel):
    output_dir: str = "data/logic-puzzles"
    num_train: int = 2000
    num_test: int = 300
    num_characters: int = 3
    max_attempts_multiplier: int = 20  # Try this many times the target count


class LogicPuzzleEncoder:
    """
    Encode knights/knaves puzzles as sequences for TRM.
    
    Format:
    - Input sequence: encodes puzzle statements
    - Output sequence: encodes solution (Knight=1, Knave=0 for each character)
    """
    
    def __init__(self, num_characters: int = 3):
        self.num_characters = num_characters
        self.characters = [chr(65 + i) for i in range(num_characters)]  # A, B, C, etc
        
        # Build vocabulary
        self.vocab = {
            'PAD': 0,
            'A': 1, 'B': 2, 'C': 3, 'D': 4,  # Support up to 4 characters
            'says': 5,
            'I_am': 6,
            'knight': 7,
            'knave': 8,
            'is_a': 9,
            'exactly': 10,
            'num_0': 11, 'num_1': 12, 'num_2': 13, 'num_3': 14, 'num_4': 15,
            'SEP': 16,
            'sol_A': 17, 'sol_B': 18, 'sol_C': 19, 'sol_D': 20,
        }
        
        self.vocab_size = len(self.vocab)
        self.seq_len = 50  # Max sequence length for input + output
        
    def encode_puzzle(self, puzzle_data: dict) -> tuple:
        """Encode puzzle to input and output sequences."""
        statements = puzzle_data['data']['statements']
        solution = puzzle_data['data']['solution']
        
        # Encode input (statements)
        input_tokens = []
        
        for speaker, statement in statements:
            # Add speaker
            if speaker in self.vocab:
                input_tokens.append(self.vocab[speaker])
                input_tokens.append(self.vocab['says'])
            
            # Parse and encode statement
            statement_lower = statement.lower()
            
            if "i am a knight" in statement_lower:
                input_tokens.extend([self.vocab['I_am'], self.vocab['knight']])
            elif "i am a knave" in statement_lower:
                input_tokens.extend([self.vocab['I_am'], self.vocab['knave']])
            elif " is a knight" in statement_lower:
                for char in self.characters:
                    if f"{char.lower()} is a knight" in statement_lower:
                        if char in self.vocab:
                            input_tokens.extend([
                                self.vocab[char],
                                self.vocab['is_a'],
                                self.vocab['knight']
                            ])
                        break
            elif " is a knave" in statement_lower:
                for char in self.characters:
                    if f"{char.lower()} is a knave" in statement_lower:
                        if char in self.vocab:
                            input_tokens.extend([
                                self.vocab[char],
                                self.vocab['is_a'],
                                self.vocab['knave']
                            ])
                        break
            elif "exactly" in statement_lower and "knights" in statement_lower:
                import re
                match = re.search(r'exactly (\d+)', statement_lower)
                if match:
                    num = int(match.group(1))
                    num_key = f'num_{num}'
                    if num_key in self.vocab:
                        input_tokens.extend([
                            self.vocab['exactly'],
                            self.vocab[num_key]
                        ])
        
        # Pad input
        input_seq = np.zeros(self.seq_len // 2, dtype=np.int32)
        input_seq[:min(len(input_tokens), len(input_seq))] = input_tokens[:len(input_seq)]
        
        # Encode output (solution)
        output_tokens = []
        for char in self.characters:
            if solution[char]:  # Knight
                output_tokens.append(self.vocab['knight'])
            else:  # Knave
                output_tokens.append(self.vocab['knave'])
        
        output_seq = np.zeros(self.seq_len // 2, dtype=np.int32)
        output_seq[:len(output_tokens)] = output_tokens
        
        full_seq = np.concatenate([input_seq, output_seq])
        
        return input_seq, output_seq, full_seq
    
    def decode_solution(self, output_seq: np.ndarray) -> dict:
        """Decode output sequence back to solution dict."""
        solution = {}
        for i, char in enumerate(self.characters):
            if i < len(output_seq):
                solution[char] = (output_seq[i] == self.vocab['knight'])
        return solution


def generate_with_retries(target_count: int, num_characters: int, max_attempts_multiplier: int) -> list:
    """Generate puzzles with multiple retry attempts."""
    puzzles = []
    attempts = 0
    max_attempts = target_count * max_attempts_multiplier
    
    print(f"  Attempting to generate {target_count} unique puzzles (max {max_attempts} attempts)...")
    
    pbar = tqdm(total=target_count)
    
    while len(puzzles) < target_count and attempts < max_attempts:
        # Generate in batches for efficiency
        batch_size = min(100, target_count - len(puzzles))
        batch = generate_puzzles(count=batch_size * 5, num_characters=num_characters)
        
        for p in batch:
            if len(puzzles) >= target_count:
                break
            puzzles.append(p)
            pbar.update(1)
        
        attempts += batch_size * 5
        
        if len(puzzles) % 50 == 0 and len(puzzles) > 0:
            print(f"    Generated {len(puzzles)}/{target_count} puzzles...")
    
    pbar.close()
    
    if len(puzzles) < target_count:
        print(f"  WARNING: Only generated {len(puzzles)}/{target_count} puzzles after {attempts} attempts")
    
    return puzzles


def augment_puzzle(puzzle_data: dict) -> dict:
    """
    Create an augmented version by:
    1. Shuffling statement order
    2. Potentially renaming characters (A->C, B->A, C->B, etc)
    """
    import copy
    import random
    
    aug = copy.deepcopy(puzzle_data)
    
    # Shuffle statements
    statements = aug['data']['statements']
    random.shuffle(statements)
    aug['data']['statements'] = statements
    
    return aug


def convert_subset(set_name: str, target_puzzles: int, config: DataProcessConfig, encoder: LogicPuzzleEncoder):
    """Generate and convert puzzles to TRM format."""
    
    print(f"\n{'='*60}")
    print(f"Generating {set_name} dataset")
    print(f"{'='*60}")
    
    # Generate base puzzles
    base_puzzles = generate_with_retries(
        target_puzzles, 
        config.num_characters, 
        config.max_attempts_multiplier
    )
    
    if len(base_puzzles) < target_puzzles * 0.5:
        print(f"ERROR: Only got {len(base_puzzles)} puzzles, need at least {target_puzzles * 0.5}")
        print("Try increasing max_attempts_multiplier or reducing num_characters")
        return
    
    # Augmentation
    num_aug = 8 if set_name == "train" else 0  # Each base puzzle gets 8 augmented versions
    
    print(f"\nCreating {num_aug}x augmentations...")
    
    results = {k: [] for k in ["inputs", "labels", "puzzle_identifiers", "puzzle_indices", "group_indices"]}
    puzzle_id = 0
    example_id = 0
    
    results["puzzle_indices"].append(0)
    results["group_indices"].append(0)
    
    for puzzle in tqdm(base_puzzles, desc="Encoding puzzles"):
        # Original + augmented versions
        for aug_idx in range(1 + num_aug):
            if aug_idx == 0:
                current_puzzle = puzzle
            else:
                current_puzzle = augment_puzzle(puzzle)
            
            # Encode puzzle
            input_seq, output_seq, full_seq = encoder.encode_puzzle(current_puzzle)
            
            # Store
            results["inputs"].append(input_seq)
            results["labels"].append(output_seq)
            example_id += 1
            puzzle_id += 1
            
            results["puzzle_indices"].append(example_id)
            results["puzzle_identifiers"].append(0)
        
        # Mark group end
        results["group_indices"].append(puzzle_id)
    
    # Convert to numpy
    results = {
        "inputs": np.stack(results["inputs"]),
        "labels": np.stack(results["labels"]),
        "group_indices": np.array(results["group_indices"], dtype=np.int32),
        "puzzle_indices": np.array(results["puzzle_indices"], dtype=np.int32),
        "puzzle_identifiers": np.array(results["puzzle_identifiers"], dtype=np.int32),
    }
    
    # Add 1 for PAD token
    results["inputs"] = results["inputs"] + 1
    results["labels"] = results["labels"] + 1
    
    # Metadata
    metadata = PuzzleDatasetMetadata(
        seq_len=encoder.seq_len // 2,
        vocab_size=encoder.vocab_size + 1,
        pad_id=0,
        ignore_label_id=0,
        blank_identifier_id=0,
        num_puzzle_identifiers=1,
        total_groups=len(results["group_indices"]) - 1,
        mean_puzzle_examples=1 + num_aug,
        total_puzzles=len(results["group_indices"]) - 1,
        sets=["all"]
    )
    
    # Save
    save_dir = os.path.join(config.output_dir, set_name)
    os.makedirs(save_dir, exist_ok=True)
    
    with open(os.path.join(save_dir, "dataset.json"), "w") as f:
        json.dump(metadata.model_dump(), f)
    
    for k, v in results.items():
        np.save(os.path.join(save_dir, f"all__{k}.npy"), v)
    
    # Save identifiers
    with open(os.path.join(config.output_dir, "identifiers.json"), "w") as f:
        json.dump(["<blank>"], f)
    
    print(f"\n✓ Saved {set_name} dataset:")
    print(f"  - Base puzzles: {len(base_puzzles)}")
    print(f"  - Total examples: {len(results['inputs'])} (with {num_aug}x augmentation)")
    print(f"  - Vocab size: {metadata.vocab_size}")
    print(f"  - Sequence length: {metadata.seq_len}")


@cli.command(singleton=True)
def preprocess_data(config: DataProcessConfig):
    """Generate logic puzzle datasets for training TRM."""
    
    encoder = LogicPuzzleEncoder(num_characters=config.num_characters)
    
    print("\n" + "="*60)
    print("LOGIC PUZZLE DATASET GENERATION")
    print("="*60)
    print(f"Target training examples: {config.num_train}")
    print(f"Target test examples: {config.num_test}")
    print(f"Number of characters: {config.num_characters}")
    print(f"Vocabulary size: {encoder.vocab_size}")
    print(f"="*60)
    
    convert_subset("train", config.num_train, config, encoder)
    convert_subset("test", config.num_test, config, encoder)
    
    print("\n" + "="*60)
    print("✓ DATASET GENERATION COMPLETE!")
    print(f"Saved to: {config.output_dir}")
    print("="*60 + "\n")


if __name__ == "__main__":
    cli()
