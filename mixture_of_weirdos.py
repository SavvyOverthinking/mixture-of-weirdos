"""
Mixture of Weirdos: Ensemble with Divergence Selection
Creates multiple recursive solvers with different characteristics,
then selects the most divergent (weird) solution.
"""

import numpy as np
from typing import List, Dict, Tuple
from recursive_solver import RecursiveSolver
from puzzle_generator import LogicPuzzle
import torch


class MixtureOfWeirdos:
    """
    Ensemble of recursive solvers optimized for diversity rather than consensus.
    """
    
    def __init__(self, n_solvers: int = 7, base_model: str = "gpt2"):
        self.n_solvers = n_solvers
        self.base_model = base_model
        self.solvers = []
        self.results = []
        
        print(f"Initializing Mixture of {n_solvers} Weirdos...")
        self._create_diverse_solvers()
    
    def _create_diverse_solvers(self):
        """Create solvers with different characteristics for diversity."""
        
        # Variation strategies
        configs = [
            # Different temperatures (exploration vs exploitation)
            {'temperature': 0.5, 'max_iterations': 6, 'name': 'conservative'},
            {'temperature': 1.0, 'max_iterations': 6, 'name': 'exploratory'},
            {'temperature': 1.5, 'max_iterations': 6, 'name': 'wild'},
            
            # Different iteration depths
            {'temperature': 0.7, 'max_iterations': 3, 'name': 'quick'},
            {'temperature': 0.7, 'max_iterations': 10, 'name': 'deep'},
            
            # Different random seeds (implicit via generation randomness)
            {'temperature': 0.8, 'max_iterations': 6, 'name': 'variant_a'},
            {'temperature': 0.8, 'max_iterations': 6, 'name': 'variant_b'},
        ]
        
        for i in range(min(self.n_solvers, len(configs))):
            config = configs[i]
            print(f"  Creating solver {i+1}: {config['name']}")
            
            solver = RecursiveSolver(
                model_name=self.base_model,
                temperature=config['temperature'],
                max_iterations=config['max_iterations']
            )
            solver.name = config['name']
            self.solvers.append(solver)
    
    def solve_ensemble(self, puzzle_text: str, characters: List[str]) -> Dict:
        """
        Solve puzzle with all solvers in the ensemble.
        
        Returns:
            - solutions: List of all solutions
            - consensus: Most common solution
            - weirdest: Most divergent solution
            - diversity_score: How different the solutions are
        """
        print(f"\nRunning {len(self.solvers)} solvers on the puzzle...")
        self.results = []
        
        for i, solver in enumerate(self.solvers):
            print(f"  Solver {i+1} ({solver.name})...", end=" ")
            result = solver.solve(puzzle_text, characters)
            result['solver_name'] = solver.name
            result['solver_id'] = i
            self.results.append(result)
            print(f"Done. Solution: {result['solution']}")
        
        # Analyze ensemble results
        analysis = self._analyze_ensemble(characters)
        
        return analysis
    
    def _analyze_ensemble(self, characters: List[str]) -> Dict:
        """Analyze the ensemble results for consensus and divergence."""
        
        solutions = [r['solution'] for r in self.results]
        
        # Find consensus (most common solution)
        consensus = self._find_consensus(solutions)
        
        # Calculate pairwise solution distances
        distances = self._calculate_solution_distances(solutions)
        
        # Find the "weirdest" solution (most distant from others)
        weirdest_idx = self._find_weirdest(distances)
        weirdest = self.results[weirdest_idx]
        
        # Calculate diversity metrics
        diversity_score = np.mean(distances[np.triu_indices_from(distances, k=1)])
        
        # Analyze reasoning path diversity
        reasoning_diversity = self._calculate_reasoning_diversity()
        
        return {
            'all_solutions': solutions,
            'consensus': consensus,
            'consensus_count': sum(1 for s in solutions if s == consensus),
            'weirdest': weirdest['solution'],
            'weirdest_solver': weirdest['solver_name'],
            'weirdest_reasoning': weirdest['reasoning_path'],
            'diversity_score': diversity_score,
            'reasoning_diversity': reasoning_diversity,
            'solution_distances': distances,
            'all_results': self.results
        }
    
    def _find_consensus(self, solutions: List[Dict]) -> Dict:
        """Find the most common solution."""
        # Convert solutions to tuples for hashing
        solution_tuples = [tuple(sorted(s.items())) for s in solutions]
        
        # Count occurrences
        from collections import Counter
        counts = Counter(solution_tuples)
        most_common = counts.most_common(1)[0][0]
        
        # Convert back to dict
        return dict(most_common)
    
    def _calculate_solution_distances(self, solutions: List[Dict]) -> np.ndarray:
        """
        Calculate pairwise Hamming distances between solutions.
        Distance = number of characters assigned differently.
        """
        n = len(solutions)
        distances = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i+1, n):
                # Count differences
                diff = sum(1 for k in solutions[i] 
                          if solutions[i][k] != solutions[j][k])
                distances[i, j] = diff
                distances[j, i] = diff
        
        return distances
    
    def _find_weirdest(self, distances: np.ndarray) -> int:
        """
        Find the solution most distant from others.
        Weirdest = highest average distance to all other solutions.
        """
        avg_distances = distances.mean(axis=1)
        weirdest_idx = np.argmax(avg_distances)
        return weirdest_idx
    
    def _calculate_reasoning_diversity(self) -> float:
        """
        Measure diversity in reasoning paths.
        Higher = more different reasoning processes.
        """
        # Simple metric: variance in number of iterations
        iterations = [len(r['reasoning_path']) for r in self.results]
        return np.std(iterations)
    
    def print_analysis(self, analysis: Dict, true_solution: Dict = None):
        """Print detailed analysis of ensemble results."""
        
        print("\n" + "="*70)
        print("MIXTURE OF WEIRDOS ANALYSIS")
        print("="*70)
        
        print(f"\nEnsemble size: {len(self.results)}")
        print(f"Solution diversity score: {analysis['diversity_score']:.2f}")
        print(f"Reasoning diversity (std iterations): {analysis['reasoning_diversity']:.2f}")
        
        print("\n--- CONSENSUS SOLUTION ---")
        print(f"Solution: {analysis['consensus']}")
        print(f"Agreement: {analysis['consensus_count']}/{len(self.results)} solvers")
        
        print("\n--- WEIRDEST SOLUTION ---")
        print(f"Solution: {analysis['weirdest']}")
        print(f"From solver: {analysis['weirdest_solver']}")
        print(f"Iterations: {len(analysis['weirdest_reasoning'])}")
        
        if true_solution:
            print("\n--- ACCURACY ---")
            consensus_correct = analysis['consensus'] == true_solution
            weirdest_correct = analysis['weirdest'] == true_solution
            
            print(f"True solution:      {true_solution}")
            print(f"Consensus correct:  {consensus_correct}")
            print(f"Weirdest correct:   {weirdest_correct}")
            
            # Count how many got it right
            correct_count = sum(1 for r in self.results 
                              if r['solution'] == true_solution)
            print(f"Solvers correct:    {correct_count}/{len(self.results)}")
        
        print("\n--- ALL SOLUTIONS ---")
        for i, result in enumerate(self.results):
            correct_mark = ""
            if true_solution and result['solution'] == true_solution:
                correct_mark = " ✓"
            print(f"  {i+1}. {result['solver_name']:15s}: {result['solution']}{correct_mark}")
        
        print("="*70 + "\n")


def run_experiment(n_puzzles: int = 3):
    """Run the full Mixture of Weirdos experiment."""
    from puzzle_generator import generate_puzzles
    
    print("="*70)
    print("MIXTURE OF WEIRDOS EXPERIMENT")
    print("Testing if divergent solutions find different valid approaches")
    print("="*70)
    
    # Generate test puzzles
    print(f"\nGenerating {n_puzzles} test puzzles...")
    puzzles = generate_puzzles(count=n_puzzles, num_characters=3)
    
    # Initialize ensemble
    mow = MixtureOfWeirdos(n_solvers=5)  # Start with 5 for speed
    
    results_summary = []
    
    # Test on each puzzle
    for i, puzzle in enumerate(puzzles):
        print(f"\n{'='*70}")
        print(f"PUZZLE {i+1}/{n_puzzles}")
        print(f"{'='*70}")
        print(puzzle['text'])
        print(f"\nTrue solution: {puzzle['data']['solution']}")
        
        # Solve with ensemble
        analysis = mow.solve_ensemble(
            puzzle['text'], 
            puzzle['data']['characters']
        )
        
        # Print analysis
        mow.print_analysis(analysis, puzzle['data']['solution'])
        
        # Record results
        results_summary.append({
            'puzzle_num': i+1,
            'consensus_correct': analysis['consensus'] == puzzle['data']['solution'],
            'weirdest_correct': analysis['weirdest'] == puzzle['data']['solution'],
            'diversity': analysis['diversity_score']
        })
    
    # Overall summary
    print("\n" + "="*70)
    print("EXPERIMENT SUMMARY")
    print("="*70)
    
    consensus_accuracy = sum(r['consensus_correct'] for r in results_summary) / n_puzzles
    weirdest_accuracy = sum(r['weirdest_correct'] for r in results_summary) / n_puzzles
    avg_diversity = sum(r['diversity'] for r in results_summary) / n_puzzles
    
    print(f"Consensus accuracy: {consensus_accuracy*100:.1f}%")
    print(f"Weirdest accuracy:  {weirdest_accuracy*100:.1f}%")
    print(f"Average diversity:  {avg_diversity:.2f}")
    
    print("\nKey insight: Does selecting for 'weirdness' find correct solutions")
    print("that differ from consensus? Or does it just amplify errors?")
    print("="*70)
    
    return results_summary


if __name__ == "__main__":
    run_experiment(n_puzzles=3)
