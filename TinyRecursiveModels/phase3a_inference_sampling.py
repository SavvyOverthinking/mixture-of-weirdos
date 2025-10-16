"""
Phase 3a: Inference-Time Sampling Experiment

Tests if we can create divergence using different sampling strategies
on the SAME trained model (no retraining needed).

If this works → divergence can come from inference-time variation
If this fails → divergence must come from training-time differences
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List
from collections import Counter
from tqdm import tqdm
import json

from trm_inference import TRMInference


class InferenceTimeSamplingExperiment:
    """Test different sampling strategies on same model."""
    
    def __init__(self, checkpoint_path: str):
        self.checkpoint_path = checkpoint_path
        self.model = TRMInference(checkpoint_path)
        
    def load_test_data(self) -> List[Dict]:
        """Load test dataset."""
        test_dir = Path("data/logic-puzzles/test")
        
        with open(test_dir / "dataset.json") as f:
            metadata = json.load(f)
        
        inputs = np.load(test_dir / "all__inputs.npy")
        labels = np.load(test_dir / "all__labels.npy")
        puzzle_indices = np.load(test_dir / "all__puzzle_indices.npy")
        
        test_data = []
        for i in range(len(puzzle_indices) - 1):
            start_idx = puzzle_indices[i]
            test_data.append({
                'input': torch.from_numpy(inputs[start_idx]),
                'target': torch.from_numpy(labels[start_idx]),
                'puzzle_id': i
            })
        
        return test_data
    
    def decode_target(self, target_seq: torch.Tensor) -> Dict[str, bool]:
        """Decode target to solution."""
        characters = ['A', 'B', 'C']
        solution = {}
        for i, char in enumerate(characters):
            if i < len(target_seq):
                token = target_seq[i].item()
                solution[char] = (token == 8)
        return solution
    
    def predict_with_sampling(self, input_seq: torch.Tensor, strategy: str) -> Dict[str, bool]:
        """
        Run inference with different sampling strategies.
        
        Strategies:
        - 'greedy': Standard argmax (deterministic)
        - 'temp_0.5': Temperature 0.5 sampling (conservative)
        - 'temp_1.0': Temperature 1.0 sampling (balanced)
        - 'temp_1.5': Temperature 1.5 sampling (exploratory)
        - 'temp_2.0': Temperature 2.0 sampling (wild)
        """
        # Add batch dimension
        if input_seq.dim() == 1:
            input_seq = input_seq.unsqueeze(0)
        
        input_seq = input_seq.to(self.model.device)
        
        # Create batch
        batch = {
            'inputs': input_seq,
            'labels': torch.zeros_like(input_seq),
            'puzzle_identifiers': torch.zeros(input_seq.size(0), dtype=torch.long, device=self.model.device)
        }
        
        # Initialize carry
        carry = self.model.model.initial_carry(batch)
        
        # Recursively move carry to device
        def move_carry_to_device(obj, device):
            if isinstance(obj, torch.Tensor):
                return obj.to(device)
            elif hasattr(obj, '__dict__'):
                for key in obj.__dict__:
                    val = getattr(obj, key)
                    if isinstance(val, torch.Tensor):
                        setattr(obj, key, val.to(device))
                    elif hasattr(val, '__dict__'):
                        move_carry_to_device(val, device)
                return obj
            return obj
        
        carry = move_carry_to_device(carry, self.model.device)
        
        # Run recursive inference
        max_steps = 16
        with torch.no_grad():
            for step in range(max_steps):
                carry, _, _, preds, all_finish = self.model.model(
                    carry=carry,
                    batch=batch,
                    return_keys=['predictions']
                )
                
                if all_finish:
                    break
            
            # Get logits for sampling
            if hasattr(carry, 'logits'):
                logits = carry.logits  # [batch, seq_len, vocab]
            elif 'predictions' in preds:
                # Already have predictions, extract logits if possible
                output = preds['predictions']
                return self.model.decode_solution(output.squeeze(0))
            else:
                # Fallback to greedy
                output = preds.get('predictions', input_seq)
                return self.model.decode_solution(output.squeeze(0))
            
            # Apply sampling strategy
            if strategy == 'greedy':
                # Standard argmax
                output = logits.argmax(dim=-1)
            
            elif strategy.startswith('temp_'):
                # Temperature sampling
                temp = float(strategy.split('_')[1])
                
                # Sample from first 3 positions (A, B, C)
                sampled_tokens = []
                for pos in range(min(3, logits.size(1))):
                    pos_logits = logits[0, pos, :] / temp  # Apply temperature
                    probs = torch.softmax(pos_logits, dim=-1)
                    sampled_token = torch.multinomial(probs, num_samples=1)
                    sampled_tokens.append(sampled_token)
                
                output = torch.cat(sampled_tokens).unsqueeze(0)
            
            else:
                # Default to greedy
                output = logits.argmax(dim=-1)
        
        return self.model.decode_solution(output.squeeze(0))
    
    def calculate_divergence(self, predictions: Dict[str, Dict[str, bool]]) -> Dict[str, float]:
        """Calculate divergence scores."""
        strategy_names = list(predictions.keys())
        divergence_scores = {}
        
        for name1 in strategy_names:
            distances = []
            for name2 in strategy_names:
                if name1 != name2:
                    sol1 = predictions[name1]
                    sol2 = predictions[name2]
                    distance = sum(sol1[k] != sol2[k] for k in sol1.keys())
                    distances.append(distance)
            
            divergence_scores[name1] = np.mean(distances) if distances else 0.0
        
        return divergence_scores
    
    def run_experiment(self):
        """Run inference-time sampling experiment."""
        print("="*70)
        print("PHASE 3a: INFERENCE-TIME SAMPLING EXPERIMENT")
        print("="*70)
        print(f"\nModel: {self.checkpoint_path}")
        print("\nTesting 5 sampling strategies:")
        print("  1. Greedy (argmax) - deterministic baseline")
        print("  2. Temperature 0.5 - conservative sampling")
        print("  3. Temperature 1.0 - balanced sampling")
        print("  4. Temperature 1.5 - exploratory sampling")
        print("  5. Temperature 2.0 - wild sampling")
        print()
        
        # Load test data
        test_data = self.load_test_data()
        print(f"Test set: {len(test_data)} puzzles\n")
        
        # Sampling strategies to test
        strategies = ['greedy', 'temp_0.5', 'temp_1.0', 'temp_1.5', 'temp_2.0']
        
        # Store results
        results = {
            'per_puzzle_predictions': [],
            'per_puzzle_divergence': [],
            'strategy_accuracy': {s: 0 for s in strategies},
            'total_puzzles': len(test_data)
        }
        
        # Run inference with each strategy
        print("Running inference with all strategies...")
        for example in tqdm(test_data, desc="Processing"):
            input_seq = example['input']
            target = self.decode_target(example['target'])
            
            # Get predictions from each strategy
            puzzle_predictions = {}
            for strategy in strategies:
                try:
                    pred = self.predict_with_sampling(input_seq, strategy)
                    puzzle_predictions[strategy] = pred
                    
                    # Track accuracy
                    if pred == target:
                        results['strategy_accuracy'][strategy] += 1
                except Exception as e:
                    print(f"\n⚠️  Error with strategy {strategy}: {e}")
                    # Fallback to greedy
                    puzzle_predictions[strategy] = self.model.decode_solution(
                        self.model.predict(input_seq)
                    )
            
            # Calculate divergence for this puzzle
            divergence_scores = self.calculate_divergence(puzzle_predictions)
            avg_divergence = np.mean(list(divergence_scores.values()))
            
            results['per_puzzle_predictions'].append({
                'puzzle_id': example['puzzle_id'],
                'target': target,
                'predictions': puzzle_predictions,
                'divergence': avg_divergence
            })
            
            results['per_puzzle_divergence'].append(avg_divergence)
        
        # Calculate statistics
        n = results['total_puzzles']
        results['avg_divergence'] = np.mean(results['per_puzzle_divergence'])
        results['max_divergence'] = np.max(results['per_puzzle_divergence'])
        results['min_divergence'] = np.min(results['per_puzzle_divergence'])
        results['puzzles_with_divergence'] = sum(1 for d in results['per_puzzle_divergence'] if d > 0)
        
        # Convert accuracy to percentages
        for strategy in strategies:
            results['strategy_accuracy'][strategy] = results['strategy_accuracy'][strategy] / n
        
        # Print results
        print("\n" + "="*70)
        print("RESULTS")
        print("="*70)
        
        print(f"\nDivergence Statistics:")
        print(f"  Average divergence: {results['avg_divergence']:.3f}")
        print(f"  Max divergence: {results['max_divergence']:.3f}")
        print(f"  Min divergence: {results['min_divergence']:.3f}")
        print(f"  Puzzles with ANY divergence: {results['puzzles_with_divergence']}/{n} ({results['puzzles_with_divergence']/n*100:.1f}%)")
        
        print(f"\nAccuracy by Strategy:")
        for strategy, acc in results['strategy_accuracy'].items():
            print(f"  {strategy:12s}: {acc:.1%}")
        
        # Key finding
        print("\n" + "="*70)
        print("INTERPRETATION")
        print("="*70)
        
        if results['avg_divergence'] == 0:
            print("\n❌ NO DIVERGENCE from sampling strategies")
            print("   Finding: Even temperature sampling produces identical outputs")
            print("   Implication: Model outputs are deterministic/very peaked")
            print("   Next step: Divergence MUST come from training-time differences")
        elif results['avg_divergence'] < 0.5:
            print("\n≈ MINIMAL DIVERGENCE from sampling")
            print("   Finding: Temperature creates some variation but not much")
            print("   Implication: Model is fairly confident in predictions")
            print("   Next step: May need training-time diversity for stronger effect")
        else:
            print("\n✓ SIGNIFICANT DIVERGENCE from sampling!")
            print("   Finding: Different temperatures produce different predictions")
            print("   Implication: Can test weirdest-selection without retraining")
            print("   Next step: Test if weirdest beats consensus on hard cases")
        
        return results


def main():
    """Run inference-time sampling experiment."""
    
    # Use one of the trained models
    checkpoint_path = "checkpoints/Logic-puzzles-ACT-torch/lateral_thinker/step_1300"
    
    experiment = InferenceTimeSamplingExperiment(checkpoint_path)
    results = experiment.run_experiment()
    
    # Save results
    output_dir = Path("results/phase_3a_diagnostic")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save summary (without full predictions to keep file size manageable)
    summary = {
        'avg_divergence': results['avg_divergence'],
        'max_divergence': results['max_divergence'],
        'puzzles_with_divergence': results['puzzles_with_divergence'],
        'total_puzzles': results['total_puzzles'],
        'strategy_accuracy': results['strategy_accuracy']
    }
    
    with open(output_dir / "inference_sampling_results.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✓ Results saved to {output_dir / 'inference_sampling_results.json'}")


if __name__ == "__main__":
    main()
