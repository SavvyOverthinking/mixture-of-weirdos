"""
Phase 3a Diagnostic: What are models actually doing?

Analyzes the 32.7% baseline to understand:
- Are models predicting constant solutions?
- What's the distribution of predictions?
- Which puzzles do they get right vs wrong?
- Is there ANY variation in behavior?
"""

import torch
import numpy as np
from pathlib import Path
from collections import Counter
from typing import Dict, List
import json

from trm_inference import TRMInference


class BaselineDiagnostic:
    """Diagnose what models are actually learning."""
    
    def __init__(self, model_path: str):
        self.model = TRMInference(model_path)
        self.predictions = []
        self.targets = []
        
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
                solution[char] = (token == 8)  # 8 = knight (True)
        return solution
    
    def analyze_model(self):
        """Run comprehensive analysis."""
        print("="*70)
        print("BASELINE DIAGNOSTIC - Phase 3a")
        print("="*70)
        print(f"\nAnalyzing model: {self.model.checkpoint_path}\n")
        
        # Load test data
        test_data = self.load_test_data()
        print(f"Test set size: {len(test_data)} puzzles\n")
        
        # Collect all predictions
        predictions = []
        targets = []
        correct = 0
        
        print("Running inference on all test cases...")
        for example in test_data:
            # Get prediction
            output = self.model.predict(example['input'])
            pred = self.model.decode_solution(output)
            target = self.decode_target(example['target'])
            
            predictions.append(pred)
            targets.append(target)
            
            if pred == target:
                correct += 1
        
        accuracy = correct / len(test_data)
        print(f"✓ Inference complete\n")
        
        # Analysis 1: Constant prediction check
        print("-"*70)
        print("ANALYSIS 1: Constant Prediction Check")
        print("-"*70)
        
        all_false = {'A': False, 'B': False, 'C': False}
        all_true = {'A': True, 'B': True, 'C': True}
        
        num_all_false = sum(1 for p in predictions if p == all_false)
        num_all_true = sum(1 for p in predictions if p == all_true)
        
        print(f"Always predicts all False: {num_all_false}/{len(predictions)} ({num_all_false/len(predictions)*100:.1f}%)")
        print(f"Always predicts all True:  {num_all_true}/{len(predictions)} ({num_all_true/len(predictions)*100:.1f}%)")
        
        if num_all_false == len(predictions):
            print("\n⚠️  MODEL IS STUCK: Predicting all False for every puzzle!")
        elif num_all_true == len(predictions):
            print("\n⚠️  MODEL IS STUCK: Predicting all True for every puzzle!")
        else:
            print("\n✓ Model shows variation in predictions")
        
        # Analysis 2: Prediction distribution
        print("\n" + "-"*70)
        print("ANALYSIS 2: Prediction Distribution")
        print("-"*70)
        
        pred_strings = [str(sorted(p.items())) for p in predictions]
        pred_counter = Counter(pred_strings)
        
        print(f"Unique predictions: {len(pred_counter)}/8 possible")
        print(f"Accuracy: {accuracy:.1%}")
        print("\nMost common predictions:")
        for pred_str, count in pred_counter.most_common(5):
            print(f"  {pred_str}: {count}/{len(predictions)} ({count/len(predictions)*100:.1f}%)")
        
        # Analysis 3: Per-character prediction bias
        print("\n" + "-"*70)
        print("ANALYSIS 3: Per-Character Prediction Bias")
        print("-"*70)
        
        for char in ['A', 'B', 'C']:
            true_preds = sum(1 for p in predictions if p[char] == True)
            false_preds = sum(1 for p in predictions if p[char] == False)
            
            true_targets = sum(1 for t in targets if t[char] == True)
            false_targets = sum(1 for t in targets if t[char] == False)
            
            print(f"\nCharacter {char}:")
            print(f"  Predicts True:  {true_preds}/{len(predictions)} ({true_preds/len(predictions)*100:.1f}%)")
            print(f"  Predicts False: {false_preds}/{len(predictions)} ({false_preds/len(predictions)*100:.1f}%)")
            print(f"  Ground truth True:  {true_targets}/{len(targets)} ({true_targets/len(targets)*100:.1f}%)")
            print(f"  Ground truth False: {false_targets}/{len(targets)} ({false_targets/len(targets)*100:.1f}%)")
        
        # Analysis 4: Correct vs incorrect cases
        print("\n" + "-"*70)
        print("ANALYSIS 4: Correct vs Incorrect Cases")
        print("-"*70)
        
        correct_cases = []
        incorrect_cases = []
        
        for i, (pred, target) in enumerate(zip(predictions, targets)):
            if pred == target:
                correct_cases.append(i)
            else:
                incorrect_cases.append(i)
        
        print(f"Correct: {len(correct_cases)}/{len(predictions)} ({len(correct_cases)/len(predictions)*100:.1f}%)")
        print(f"Incorrect: {len(incorrect_cases)}/{len(predictions)} ({len(incorrect_cases)/len(predictions)*100:.1f}%)")
        
        if correct_cases:
            print("\nFirst 5 correct predictions:")
            for i in correct_cases[:5]:
                print(f"  Puzzle {i}: {predictions[i]}")
        
        if incorrect_cases:
            print("\nFirst 5 incorrect predictions:")
            for i in incorrect_cases[:5]:
                print(f"  Puzzle {i}:")
                print(f"    Predicted: {predictions[i]}")
                print(f"    Target:    {targets[i]}")
        
        # Analysis 5: Is the model learning anything meaningful?
        print("\n" + "-"*70)
        print("ANALYSIS 5: Learning Signal Check")
        print("-"*70)
        
        # Compare to random baselines
        random_accuracy_guess_all_false = sum(1 for t in targets if t == all_false) / len(targets)
        random_accuracy_guess_all_true = sum(1 for t in targets if t == all_true) / len(targets)
        random_accuracy_uniform = 1/8  # 2^3 = 8 possible solutions
        
        print(f"Model accuracy:            {accuracy:.1%}")
        print(f"Always guess 'all False':  {random_accuracy_guess_all_false:.1%}")
        print(f"Always guess 'all True':   {random_accuracy_guess_all_true:.1%}")
        print(f"Uniform random guess:      {random_accuracy_uniform:.1%}")
        
        if accuracy < random_accuracy_uniform * 1.5:
            print("\n⚠️  WARNING: Model barely better than random!")
            print("   Consider: longer training, better initialization, or different architecture")
        elif accuracy > 0.5:
            print("\n✓ Model shows meaningful learning")
        else:
            print("\n≈ Model shows some learning but performance is mediocre")
        
        # Summary
        print("\n" + "="*70)
        print("DIAGNOSTIC SUMMARY")
        print("="*70)
        
        is_stuck = num_all_false == len(predictions) or num_all_true == len(predictions)
        has_variation = len(pred_counter) > 2
        is_learning = accuracy > random_accuracy_uniform * 1.5
        
        print(f"\nModel status:")
        print(f"  Stuck at constant: {'YES ⚠️' if is_stuck else 'NO ✓'}")
        print(f"  Shows variation: {'YES ✓' if has_variation else 'NO ⚠️'}")
        print(f"  Learning signal: {'YES ✓' if is_learning else 'WEAK ⚠️'}")
        print(f"  Accuracy: {accuracy:.1%}")
        
        if is_stuck:
            print("\n❌ CRITICAL: Model is stuck. Fix baseline before testing diversity.")
            print("   Recommendations:")
            print("   - Check training loss convergence")
            print("   - Try different learning rate")
            print("   - Verify data loading is correct")
        elif not has_variation:
            print("\n⚠️  Model shows minimal variation. Diversity experiments may struggle.")
        elif not is_learning:
            print("\n⚠️  Model learning is weak. Consider improving baseline first.")
        else:
            print("\n✓ Baseline appears reasonable. Proceed with diversity experiments.")
        
        return {
            'accuracy': accuracy,
            'unique_predictions': len(pred_counter),
            'stuck_at_constant': is_stuck,
            'has_variation': has_variation,
            'is_learning': is_learning,
            'predictions': predictions,
            'targets': targets
        }


def main():
    """Run baseline diagnostic."""
    
    # Test one of the philosophical models
    model_path = "checkpoints/Logic-puzzles-ACT-torch/lateral_thinker/step_1300"
    
    print("Testing baseline model...")
    diagnostic = BaselineDiagnostic(model_path)
    results = diagnostic.analyze_model()
    
    # Save results
    output_dir = Path("results/phase_3a_diagnostic")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / "baseline_diagnostic.json", 'w') as f:
        json.dump({
            'accuracy': results['accuracy'],
            'unique_predictions': results['unique_predictions'],
            'stuck_at_constant': results['stuck_at_constant'],
            'has_variation': results['has_variation'],
            'is_learning': results['is_learning']
        }, f, indent=2)
    
    print(f"\n✓ Results saved to {output_dir / 'baseline_diagnostic.json'}")


if __name__ == "__main__":
    main()
