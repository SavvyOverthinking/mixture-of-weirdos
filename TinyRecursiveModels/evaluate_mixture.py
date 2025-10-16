"""
Mixture of Weirdos Evaluation
Tests if selecting the most divergent solution beats consensus voting.
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from collections import Counter
import json
from tqdm import tqdm

from pretrain import create_model, PretrainConfig
from puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig


class MixtureOfWeirdosEvaluator:
    """
    Evaluates ensemble of TRM models using divergence selection.
    """
    
    def __init__(self, checkpoint_dir: str, model_names: List[str], device: str = "cuda"):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.model_names = model_names
        self.device = device if torch.cuda.is_available() else "cpu"
        
        self.models = {}
        self.configs = {}
        
        print(f"Using device: {self.device}")
        print(f"Loading {len(model_names)} models...")
        
        for name in model_names:
            self._load_model(name)
    
    def _load_model(self, model_name: str):
        """Load a trained model checkpoint."""
        model_dir = self.checkpoint_dir / model_name
        
        # Load config
        import yaml
        with open(model_dir / "all_config.yaml") as f:
            config_dict = yaml.safe_load(f)
        
        # Find latest checkpoint
        checkpoints = list(model_dir.glob("step_*"))
        if not checkpoints:
            raise ValueError(f"No checkpoints found in {model_dir}")
        
        latest_checkpoint = max(checkpoints, key=lambda p: int(p.name.split('_')[1]))
        
        print(f"  Loading {model_name} from {latest_checkpoint.name}...")
        
        # Load model (simplified - we need to adapt this to the actual loading logic)
        # For now, store the checkpoint path
        self.models[model_name] = {
            'checkpoint_path': str(latest_checkpoint),
            'config': config_dict
        }
        self.configs[model_name] = config_dict
    
    def evaluate_on_test_set(self, test_data_path: str) -> Dict:
        """
        Run all models on test set and analyze results.
        
        Returns dictionary with:
        - all_predictions: predictions from each model
        - consensus_accuracy: accuracy of majority vote
        - weirdest_accuracy: accuracy of most divergent solution
        - individual_accuracies: accuracy of each model
        - diversity_metrics: measures of solution diversity
        """
        
        print("\nLoading test dataset...")
        # Load test puzzles
        test_loader = self._load_test_data(test_data_path)
        
        print(f"Evaluating on {len(test_loader)} test puzzles...")
        
        results = {
            'all_predictions': {name: [] for name in self.model_names},
            'true_labels': [],
            'consensus_solutions': [],
            'weirdest_solutions': [],
            'diversity_scores': []
        }
        
        for batch_idx, batch in enumerate(tqdm(test_loader)):
            # Get predictions from all models
            predictions = {}
            for model_name in self.model_names:
                pred = self._predict(model_name, batch)
                predictions[model_name] = pred
                results['all_predictions'][model_name].append(pred)
            
            # Store true label
            true_label = self._extract_true_label(batch)
            results['true_labels'].append(true_label)
            
            # Calculate consensus
            consensus = self._find_consensus(predictions)
            results['consensus_solutions'].append(consensus)
            
            # Calculate weirdest
            weirdest, diversity = self._find_weirdest(predictions)
            results['weirdest_solutions'].append(weirdest)
            results['diversity_scores'].append(diversity)
        
        # Calculate accuracies
        analysis = self._analyze_results(results)
        
        return analysis
    
    def _load_test_data(self, test_data_path: str):
        """Load test dataset."""
        # Simplified - return list of test examples
        # In practice, we'd use the actual PuzzleDataset loader
        
        import numpy as np
        
        test_dir = Path(test_data_path) / "test"
        
        inputs = np.load(test_dir / "all__inputs.npy")
        labels = np.load(test_dir / "all__labels.npy")
        
        # Create batches
        test_data = []
        for i in range(len(inputs)):
            test_data.append({
                'input': torch.from_numpy(inputs[i]),
                'label': torch.from_numpy(labels[i])
            })
        
        return test_data
    
    def _predict(self, model_name: str, batch: Dict) -> np.ndarray:
        """Get prediction from a specific model."""
        # Placeholder - actual inference would load and run the model
        # For now, return dummy prediction
        
        # In real implementation:
        # 1. Load model weights
        # 2. Run forward pass
        # 3. Decode output to solution
        
        # For proof of concept, return random prediction
        return np.random.randint(0, 2, size=3)  # 3 characters, Knight (1) or Knave (0)
    
    def _extract_true_label(self, batch: Dict) -> np.ndarray:
        """Extract true solution from batch."""
        return batch['label'].numpy()
    
    def _find_consensus(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Find most common solution (majority vote)."""
        # Convert predictions to tuples for counting
        pred_tuples = [tuple(pred) for pred in predictions.values()]
        
        # Count occurrences
        counts = Counter(pred_tuples)
        consensus = counts.most_common(1)[0][0]
        
        return np.array(consensus)
    
    def _find_weirdest(self, predictions: Dict[str, np.ndarray]) -> Tuple[np.ndarray, float]:
        """
        Find most divergent solution.
        
        Returns:
            - weirdest solution
            - average diversity score
        """
        pred_list = list(predictions.values())
        n_models = len(pred_list)
        
        # Calculate pairwise Hamming distances
        distances = np.zeros(n_models)
        
        for i in range(n_models):
            for j in range(n_models):
                if i != j:
                    # Hamming distance
                    distances[i] += np.sum(pred_list[i] != pred_list[j])
        
        # Normalize by number of comparisons
        distances = distances / (n_models - 1)
        
        # Most divergent is highest average distance
        weirdest_idx = np.argmax(distances)
        weirdest = pred_list[weirdest_idx]
        
        # Overall diversity is average pairwise distance
        diversity = np.mean([np.sum(pred_list[i] != pred_list[j]) 
                           for i in range(n_models) 
                           for j in range(i+1, n_models)])
        
        return weirdest, diversity
    
    def _analyze_results(self, results: Dict) -> Dict:
        """Calculate final accuracy metrics."""
        
        n_puzzles = len(results['true_labels'])
        
        # Consensus accuracy
        consensus_correct = sum(
            np.array_equal(pred, true) 
            for pred, true in zip(results['consensus_solutions'], results['true_labels'])
        )
        consensus_acc = consensus_correct / n_puzzles
        
        # Weirdest accuracy
        weirdest_correct = sum(
            np.array_equal(pred, true) 
            for pred, true in zip(results['weirdest_solutions'], results['true_labels'])
        )
        weirdest_acc = weirdest_correct / n_puzzles
        
        # Individual model accuracies
        individual_accs = {}
        for model_name in self.model_names:
            correct = sum(
                np.array_equal(pred, true)
                for pred, true in zip(results['all_predictions'][model_name], results['true_labels'])
            )
            individual_accs[model_name] = correct / n_puzzles
        
        # Average diversity
        avg_diversity = np.mean(results['diversity_scores'])
        
        # Find cases where weirdest was right but consensus was wrong
        divergence_wins = []
        for i in range(n_puzzles):
            consensus_wrong = not np.array_equal(results['consensus_solutions'][i], results['true_labels'][i])
            weirdest_right = np.array_equal(results['weirdest_solutions'][i], results['true_labels'][i])
            
            if consensus_wrong and weirdest_right:
                divergence_wins.append(i)
        
        return {
            'consensus_accuracy': consensus_acc,
            'weirdest_accuracy': weirdest_acc,
            'individual_accuracies': individual_accs,
            'average_diversity': avg_diversity,
            'total_puzzles': n_puzzles,
            'divergence_wins': len(divergence_wins),
            'divergence_win_rate': len(divergence_wins) / n_puzzles,
            'divergence_win_indices': divergence_wins
        }
    
    def print_results(self, analysis: Dict):
        """Print formatted results."""
        
        print("\n" + "="*70)
        print("MIXTURE OF WEIRDOS EVALUATION RESULTS")
        print("="*70)
        
        print(f"\nTotal test puzzles: {analysis['total_puzzles']}")
        print(f"Average solution diversity: {analysis['average_diversity']:.2f}")
        
        print("\n--- ACCURACY COMPARISON ---")
        print(f"Consensus (majority vote):  {analysis['consensus_accuracy']*100:.1f}%")
        print(f"Weirdest (most divergent):  {analysis['weirdest_accuracy']*100:.1f}%")
        
        print("\n--- INDIVIDUAL MODEL ACCURACIES ---")
        for model_name, acc in analysis['individual_accuracies'].items():
            print(f"  {model_name:25s}: {acc*100:.1f}%")
        
        print("\n--- KEY FINDING ---")
        print(f"Cases where weirdest was RIGHT but consensus was WRONG: {analysis['divergence_wins']}")
        print(f"Divergence win rate: {analysis['divergence_win_rate']*100:.1f}%")
        
        if analysis['weirdest_accuracy'] > analysis['consensus_accuracy']:
            print("\n✓ HYPOTHESIS CONFIRMED: Selecting for divergence beats consensus!")
        elif analysis['weirdest_accuracy'] < analysis['consensus_accuracy']:
            print("\n✗ HYPOTHESIS REJECTED: Consensus beats divergence selection")
        else:
            print("\n= HYPOTHESIS INCONCLUSIVE: Weirdest and consensus tied")
        
        print("="*70 + "\n")


def main():
    """Run the Mixture of Weirdos evaluation."""
    
    # Configuration
    checkpoint_dir = "checkpoints/Logic-puzzles-ACT-torch"
    test_data_path = "data/logic-puzzles"
    
    model_names = [
        "trm_conservative_v2",
        "trm_deep_v2",
        "trm_fast_v2",
        "trm_exploratory_v2",
        "trm_wide_v2"
    ]
    
    # Create evaluator
    evaluator = MixtureOfWeirdosEvaluator(
        checkpoint_dir=checkpoint_dir,
        model_names=model_names
    )
    
    # Run evaluation
    results = evaluator.evaluate_on_test_set(test_data_path)
    
    # Print results
    evaluator.print_results(results)
    
    # Save results
    output_file = "mixture_of_weirdos_results.json"
    with open(output_file, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in results.items()
        }
        json.dump(serializable_results, f, indent=2)
    
    print(f"Results saved to {output_file}")


if __name__ == "__main__":
    main()
