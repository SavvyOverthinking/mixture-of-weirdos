"""
MIXTURE OF WEIRDOS EVALUATION - EXPERIMENT 2
Tests philosophical diversity approach

Usage:
  python evaluate_philosophical.py
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List
from collections import Counter
from tqdm import tqdm
import json

from trm_inference import TRMInference


class PhilosophicalMixtureEvaluator:
    """Evaluates Mixture of Weirdos with philosophical diversity models."""
    
    def __init__(self, checkpoint_dir: str = "checkpoints/Logic-puzzles-ACT-torch"):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.models = {}
        self.model_names = [
            "lateral_thinker",
            "deep_analyzer",
            "assumption_challenger",
            "systematic_decomposer",
            "fast_matcher"
        ]
        self.model_descriptions = {
            "lateral_thinker": "Lateral Thinker (explores unexpected solutions)",
            "deep_analyzer": "Deep Analyzer (follows logic chains deeply)",
            "assumption_challenger": "Assumption Challenger (questions conclusions)",
            "systematic_decomposer": "Systematic Decomposer (divide and conquer)",
            "fast_matcher": "Fast Pattern Matcher (quick intuition)"
        }
        
        # Load all models
        print("Loading philosophical models...")
        for name in self.model_names:
            # Try step_1300 first (500 epochs), then step_31250
            checkpoint_path = self.checkpoint_dir / name / "step_1300"
            if not checkpoint_path.exists():
                checkpoint_path = self.checkpoint_dir / name / "step_31250"
            
            if checkpoint_path.exists():
                print(f"  Loading {self.model_descriptions[name]}...")
                self.models[name] = TRMInference(str(checkpoint_path))
            else:
                print(f"  WARNING: {name} checkpoint not found at {checkpoint_path}")
        
        print(f"✓ Loaded {len(self.models)} models\n")
    
    def load_test_data(self) -> List[Dict]:
        """Load test dataset directly from numpy files."""
        test_dir = Path("data/logic-puzzles/test")
        
        # Load metadata
        with open(test_dir / "dataset.json") as f:
            metadata = json.load(f)
        
        # Load the actual data arrays
        inputs = np.load(test_dir / "all__inputs.npy")
        labels = np.load(test_dir / "all__labels.npy")
        puzzle_indices = np.load(test_dir / "all__puzzle_indices.npy")
        
        # Extract individual puzzles
        test_data = []
        for i in range(len(puzzle_indices) - 1):
            start_idx = puzzle_indices[i]
            
            test_data.append({
                'input': torch.from_numpy(inputs[start_idx]),
                'target': torch.from_numpy(labels[start_idx]),
                'puzzle_id': i
            })
        
        return test_data
    
    def predict_ensemble(self, input_seq: torch.Tensor) -> Dict[str, Dict[str, bool]]:
        """Get predictions from all models for a single input."""
        predictions = {}
        
        for name, model in self.models.items():
            output = model.predict(input_seq)
            solution = model.decode_solution(output)
            predictions[name] = solution
        
        return predictions
    
    def calculate_divergence(self, predictions: Dict[str, Dict[str, bool]]) -> Dict[str, float]:
        """
        Calculate how divergent each prediction is from the ensemble.
        Divergence = average Hamming distance to all other predictions.
        """
        model_names = list(predictions.keys())
        divergence_scores = {}
        
        for name1 in model_names:
            distances = []
            for name2 in model_names:
                if name1 != name2:
                    sol1 = predictions[name1]
                    sol2 = predictions[name2]
                    distance = sum(sol1[k] != sol2[k] for k in sol1.keys())
                    distances.append(distance)
            
            divergence_scores[name1] = np.mean(distances) if distances else 0.0
        
        return divergence_scores
    
    def get_consensus(self, predictions: Dict[str, Dict[str, bool]]) -> Dict[str, bool]:
        """Get consensus solution via majority vote on each character."""
        characters = ['A', 'B', 'C']
        consensus = {}
        
        for char in characters:
            votes = [pred[char] for pred in predictions.values()]
            consensus[char] = Counter(votes).most_common(1)[0][0]
        
        return consensus
    
    def solutions_match(self, sol1: Dict[str, bool], sol2: Dict[str, bool]) -> bool:
        """Check if two solutions are identical."""
        return all(sol1[k] == sol2[k] for k in sol1.keys())
    
    def decode_target(self, target_seq: torch.Tensor) -> Dict[str, bool]:
        """Decode target sequence to solution."""
        characters = ['A', 'B', 'C']
        solution = {}
        
        for i, char in enumerate(characters):
            if i < len(target_seq):
                token = target_seq[i].item()
                solution[char] = (token == 8)
        
        return solution
    
    def evaluate(self) -> Dict:
        """Run full Mixture of Weirdos evaluation."""
        print("="*70)
        print("EXPERIMENT 2: PHILOSOPHICAL DIVERSITY EVALUATION")
        print("="*70)
        
        # Load test data
        print("\nLoading test data...")
        test_data = self.load_test_data()
        print(f"✓ Loaded {len(test_data)} test examples\n")
        
        # Results storage
        results = {
            'individual_correct': {name: 0 for name in self.model_names if name in self.models},
            'consensus_correct': 0,
            'weirdest_correct': 0,
            'random_correct': 0,
            'cases_where_weirdest_beats_consensus': [],
            'cases_where_consensus_beats_weirdest': [],
            'divergence_scores': [],
            'per_puzzle_divergence': [],
            'total_examples': len(test_data),
            'model_descriptions': self.model_descriptions
        }
        
        # Evaluate each test example
        print("Evaluating on test set...")
        for example in tqdm(test_data, desc="Processing"):
            input_seq = example['input']
            target_solution = self.decode_target(example['target'])
            
            # Get predictions from all models
            predictions = self.predict_ensemble(input_seq)
            
            # Calculate divergence
            divergence_scores = self.calculate_divergence(predictions)
            avg_divergence = np.mean(list(divergence_scores.values()))
            results['divergence_scores'].append(avg_divergence)
            results['per_puzzle_divergence'].append({
                'puzzle_id': example['puzzle_id'],
                'divergence': avg_divergence,
                'predictions': {k: str(v) for k, v in predictions.items()}
            })
            
            # Get consensus and weirdest
            consensus = self.get_consensus(predictions)
            weirdest_model = max(divergence_scores.items(), key=lambda x: x[1])[0]
            weirdest = predictions[weirdest_model]
            random_model = np.random.choice(list(self.models.keys()))
            random_pred = predictions[random_model]
            
            # Check correctness
            consensus_correct = self.solutions_match(consensus, target_solution)
            weirdest_correct = self.solutions_match(weirdest, target_solution)
            random_correct = self.solutions_match(random_pred, target_solution)
            
            # Update counters
            if consensus_correct:
                results['consensus_correct'] += 1
            if weirdest_correct:
                results['weirdest_correct'] += 1
            if random_correct:
                results['random_correct'] += 1
            
            # Track individual model accuracy
            for name, pred in predictions.items():
                if self.solutions_match(pred, target_solution):
                    results['individual_correct'][name] += 1
            
            # Track interesting cases
            if weirdest_correct and not consensus_correct:
                results['cases_where_weirdest_beats_consensus'].append({
                    'puzzle_id': example['puzzle_id'],
                    'consensus': consensus,
                    'weirdest': weirdest,
                    'weirdest_model': weirdest_model,
                    'target': target_solution,
                    'divergence': divergence_scores[weirdest_model],
                    'all_predictions': predictions
                })
            
            if consensus_correct and not weirdest_correct:
                results['cases_where_consensus_beats_weirdest'].append({
                    'puzzle_id': example['puzzle_id'],
                    'consensus': consensus,
                    'weirdest': weirdest,
                    'weirdest_model': weirdest_model,
                    'target': target_solution,
                    'divergence': divergence_scores[weirdest_model],
                    'all_predictions': predictions
                })
        
        # Calculate statistics
        n = results['total_examples']
        results['consensus_accuracy'] = results['consensus_correct'] / n
        results['weirdest_accuracy'] = results['weirdest_correct'] / n
        results['random_accuracy'] = results['random_correct'] / n
        results['individual_accuracy'] = {
            name: count / n for name, count in results['individual_correct'].items()
        }
        results['avg_divergence'] = np.mean(results['divergence_scores'])
        results['max_divergence'] = np.max(results['divergence_scores'])
        results['min_divergence'] = np.min(results['divergence_scores'])
        results['divergence_std'] = np.std(results['divergence_scores'])
        
        # Calculate how many puzzles had ANY divergence
        results['puzzles_with_divergence'] = sum(1 for d in results['divergence_scores'] if d > 0)
        results['percent_diverse'] = results['puzzles_with_divergence'] / n
        
        return results
    
    def print_results(self, results: Dict):
        """Print evaluation results."""
        print("\n" + "="*70)
        print("RESULTS - EXPERIMENT 2: PHILOSOPHICAL DIVERSITY")
        print("="*70)
        
        print(f"\nTotal test examples: {results['total_examples']}")
        print(f"Puzzles with divergence: {results['puzzles_with_divergence']} ({results['percent_diverse']:.1%})")
        print(f"Average divergence: {results['avg_divergence']:.3f}")
        print(f"Divergence range: {results['min_divergence']:.3f} - {results['max_divergence']:.3f}")
        print(f"Divergence std dev: {results['divergence_std']:.3f}")
        
        print("\n" + "-"*70)
        print("ACCURACY COMPARISON")
        print("-"*70)
        
        print(f"\nConsensus (majority vote): {results['consensus_accuracy']:.1%}")
        print(f"Weirdest (most divergent): {results['weirdest_accuracy']:.1%}")
        print(f"Random baseline:           {results['random_accuracy']:.1%}")
        
        print("\nIndividual model accuracy:")
        for name, acc in results['individual_accuracy'].items():
            desc = results['model_descriptions'][name]
            print(f"  {desc:50s}: {acc:.1%}")
        
        print("\n" + "-"*70)
        print("KEY FINDINGS")
        print("-"*70)
        
        weirdest_wins = len(results['cases_where_weirdest_beats_consensus'])
        consensus_wins = len(results['cases_where_consensus_beats_weirdest'])
        
        print(f"\nCases where WEIRDEST correct, CONSENSUS wrong: {weirdest_wins}")
        print(f"Cases where CONSENSUS correct, WEIRDEST wrong: {consensus_wins}")
        
        if results['avg_divergence'] > 0:
            print(f"\n✓ BEHAVIORAL DIVERSITY ACHIEVED!")
            print(f"  Average divergence: {results['avg_divergence']:.3f}")
            print(f"  {results['percent_diverse']:.1%} of puzzles showed diverse predictions")
        else:
            print(f"\n✗ NO BEHAVIORAL DIVERSITY")
            print(f"  Models still converged to identical predictions")
        
        if weirdest_wins > 0:
            print(f"\n✓ WEIRDEST found {weirdest_wins} correct solutions that consensus missed!")
            print("\nExample cases where weirdness won:")
            for i, case in enumerate(results['cases_where_weirdest_beats_consensus'][:3]):
                print(f"\n  Case {i+1} (Puzzle {case['puzzle_id']}):")
                print(f"    Weirdest model: {results['model_descriptions'][case['weirdest_model']]}")
                print(f"    Divergence: {case['divergence']:.2f}")
                print(f"    Target:    {case['target']}")
                print(f"    Consensus: {case['consensus']} ✗")
                print(f"    Weirdest:  {case['weirdest']} ✓")
        
        print("\n" + "="*70)
        print("INTERPRETATION")
        print("="*70)
        
        if results['avg_divergence'] == 0:
            print("\n✗ EXPERIMENT 2 FAILED:")
            print("  Even philosophical training didn't create behavioral diversity.")
            print("  Need more extreme interventions (different data, diversity loss, etc.)")
        elif results['weirdest_accuracy'] > results['consensus_accuracy']:
            print("\n✓ HYPOTHESIS STRONGLY SUPPORTED:")
            print("  1. Philosophical training created behavioral diversity")
            print("  2. Selecting divergent solutions outperforms consensus")
            print("  3. Mixture of Weirdos mechanism validated!")
        elif weirdest_wins > 0:
            print("\n≈ HYPOTHESIS PARTIALLY SUPPORTED:")
            print("  1. Philosophical training created behavioral diversity")
            print("  2. Weirdest sometimes finds truth consensus misses")
            print("  3. Effect size smaller than hoped, but mechanism works")
        else:
            print("\n≈ MIXED RESULTS:")
            print("  1. Philosophical training created behavioral diversity ✓")
            print("  2. But divergence doesn't correlate with correctness")
            print("  3. May need different selection criteria")
        
        print("\n" + "="*70)
        
        return results


def main():
    """Run Experiment 2 evaluation."""
    
    # Create evaluator
    evaluator = PhilosophicalMixtureEvaluator()
    
    if len(evaluator.models) < 5:
        print(f"\n⚠️  WARNING: Only {len(evaluator.models)}/5 models found!")
        print("Make sure you've trained all philosophical models first:")
        print("  python train_philosophical.bat")
        print("\nProceeding with available models...\n")
    
    # Run evaluation
    results = evaluator.evaluate()
    
    # Print results
    evaluator.print_results(results)
    
    # Save results
    output_path = Path("results/experiment_2")
    output_path.mkdir(parents=True, exist_ok=True)
    
    with open(output_path / "philosophical_results.json", 'w') as f:
        # Convert numpy types for JSON serialization
        results_json = {}
        for k, v in results.items():
            if isinstance(v, np.ndarray):
                results_json[k] = v.tolist()
            elif isinstance(v, (np.floating, np.integer)):
                results_json[k] = float(v)
            else:
                results_json[k] = v
        json.dump(results_json, f, indent=2)
    
    print(f"\n✓ Results saved to {output_path / 'philosophical_results.json'}")


if __name__ == "__main__":
    main()
