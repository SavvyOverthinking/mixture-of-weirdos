"""
Recursive Reasoning Solver
Implements simplified TRM-style recursive refinement for logic puzzles.
"""

import torch
import re
from typing import Dict, List, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer
import random


class RecursiveSolver:
    """
    Simplified recursive reasoning solver.
    Maintains a solution guess and reasoning scratchpad, iteratively refining both.
    """
    
    def __init__(self, model_name: str = "gpt2", temperature: float = 0.7, 
                 max_iterations: int = 8, device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.temperature = temperature
        self.max_iterations = max_iterations
        self.reasoning_history = []
        
    def solve(self, puzzle_text: str, characters: List[str]) -> Dict:
        """
        Solve a logic puzzle using recursive refinement.
        
        Returns:
            - solution: Dict mapping characters to Knight (True) or Knave (False)
            - reasoning_path: List of reasoning steps taken
            - iterations: Number of refinement iterations
        """
        self.reasoning_history = []
        
        # Initialize solution guess (random)
        current_solution = {char: random.choice([True, False]) for char in characters}
        
        # Initialize reasoning scratchpad
        scratchpad = "Starting to analyze the puzzle..."
        
        # Recursive refinement loop
        for iteration in range(self.max_iterations):
            # THINK: Update reasoning based on puzzle, current solution, and scratchpad
            new_scratchpad = self._think(puzzle_text, current_solution, scratchpad)
            
            # ACT: Update solution based on refined reasoning
            new_solution = self._act(puzzle_text, new_scratchpad, current_solution, characters)
            
            # Record this iteration
            self.reasoning_history.append({
                'iteration': iteration,
                'solution': new_solution.copy(),
                'reasoning': new_scratchpad
            })
            
            # Check if solution stabilized
            if new_solution == current_solution:
                print(f"Converged at iteration {iteration}")
                break
            
            current_solution = new_solution
            scratchpad = new_scratchpad
        
        return {
            'solution': current_solution,
            'reasoning_path': self.reasoning_history,
            'iterations': len(self.reasoning_history)
        }
    
    def _think(self, puzzle_text: str, current_solution: Dict, 
               scratchpad: str) -> str:
        """
        THINK step: Generate reasoning about the puzzle.
        Updates the scratchpad based on puzzle, current guess, and previous reasoning.
        """
        prompt = self._build_think_prompt(puzzle_text, current_solution, scratchpad)
        
        # Generate new reasoning
        new_reasoning = self._generate_text(prompt, max_length=200)
        
        return new_reasoning
    
    def _act(self, puzzle_text: str, reasoning: str, 
             current_solution: Dict, characters: List[str]) -> Dict:
        """
        ACT step: Update solution based on reasoning.
        Generates a new solution guess based on the refined reasoning.
        """
        prompt = self._build_act_prompt(puzzle_text, reasoning, current_solution, characters)
        
        # Generate new solution
        response = self._generate_text(prompt, max_length=150)
        
        # Parse the response to extract solution
        new_solution = self._parse_solution(response, characters, current_solution)
        
        return new_solution
    
    def _build_think_prompt(self, puzzle_text: str, current_solution: Dict, 
                           scratchpad: str) -> str:
        """Build prompt for THINK step."""
        solution_str = ", ".join([f"{k}={'Knight' if v else 'Knave'}" 
                                 for k, v in current_solution.items()])
        
        prompt = f"""Logic Puzzle:
{puzzle_text}

Current guess: {solution_str}

Previous reasoning: {scratchpad}

Analyze this puzzle carefully. Check if the current guess is consistent with all statements. Think step by step about what each statement tells us.

Reasoning:"""
        
        return prompt
    
    def _build_act_prompt(self, puzzle_text: str, reasoning: str, 
                         current_solution: Dict, characters: List[str]) -> str:
        """Build prompt for ACT step."""
        solution_str = ", ".join([f"{k}={'Knight' if v else 'Knave'}" 
                                 for k, v in current_solution.items()])
        
        prompt = f"""Based on this reasoning:
{reasoning}

About this puzzle:
{puzzle_text}

Current guess: {solution_str}

Provide an improved solution. Format your answer as:
A: Knight/Knave
B: Knight/Knave
C: Knight/Knave

Solution:
"""
        
        return prompt
    
    def _generate_text(self, prompt: str, max_length: int = 150) -> str:
        """Generate text using the language model."""
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, 
                               max_length=512).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                temperature=self.temperature,
                do_sample=True,
                top_p=0.9,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the newly generated part
        response = generated_text[len(prompt):].strip()
        
        return response
    
    def _parse_solution(self, response: str, characters: List[str], 
                       fallback: Dict) -> Dict:
        """
        Parse a solution from model output.
        Falls back to current solution if parsing fails.
        """
        solution = fallback.copy()
        
        # Try to extract character assignments
        for char in characters:
            # Look for patterns like "A: Knight" or "A is a Knight"
            patterns = [
                rf"{char}:\s*(Knight|Knave)",
                rf"{char}\s+is\s+a\s+(Knight|Knave)",
                rf"{char}\s*=\s*(Knight|Knave)"
            ]
            
            for pattern in patterns:
                match = re.search(pattern, response, re.IGNORECASE)
                if match:
                    role = match.group(1).lower()
                    solution[char] = (role == "knight")
                    break
        
        return solution
    
    def get_reasoning_summary(self) -> str:
        """Get a summary of the reasoning process."""
        if not self.reasoning_history:
            return "No reasoning history available."
        
        summary = f"Recursive reasoning over {len(self.reasoning_history)} iterations:\n\n"
        
        for step in self.reasoning_history:
            solution_str = ", ".join([f"{k}={'K' if v else 'Kn'}" 
                                     for k, v in step['solution'].items()])
            summary += f"Iteration {step['iteration']}: {solution_str}\n"
            summary += f"  Reasoning: {step['reasoning'][:100]}...\n\n"
        
        return summary


def test_solver():
    """Test the recursive solver on a puzzle."""
    from puzzle_generator import generate_puzzles
    
    print("Generating test puzzle...")
    puzzles = generate_puzzles(count=1, num_characters=3)
    puzzle = puzzles[0]
    
    print("\n" + "="*60)
    print(puzzle['text'])
    print(f"\nTrue solution: {puzzle['data']['solution']}")
    print("="*60 + "\n")
    
    print("Initializing solver...")
    solver = RecursiveSolver(temperature=0.8, max_iterations=6)
    
    print("Solving...")
    result = solver.solve(puzzle['text'], puzzle['data']['characters'])
    
    print("\n" + "="*60)
    print("SOLVER RESULT:")
    print(f"Found solution: {result['solution']}")
    print(f"True solution:  {puzzle['data']['solution']}")
    print(f"Iterations: {result['iterations']}")
    
    # Verify if correct
    correct = result['solution'] == puzzle['data']['solution']
    print(f"Correct: {correct}")
    
    print("\n" + solver.get_reasoning_summary())
    
    return result


if __name__ == "__main__":
    test_solver()
