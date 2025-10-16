"""
Logic Puzzle Generator
Creates knights/knaves style puzzles with verifiable solutions.
"""

import random
from typing import List, Dict, Tuple
import itertools

class LogicPuzzle:
    """
    Knights always tell truth, Knaves always lie.
    """
    
    def __init__(self, num_characters: int = 3):
        self.num_characters = num_characters
        self.characters = [chr(65 + i) for i in range(num_characters)]  # A, B, C, etc.
        self.solution = None
        self.statements = []
        
    def generate(self) -> Dict:
        """Generate a solvable puzzle with unique solution."""
        # Randomly assign each character as Knight (True) or Knave (False)
        self.solution = {char: random.choice([True, False]) 
                        for char in self.characters}
        
        # Generate statements that are consistent with the solution
        self.statements = self._generate_statements()
        
        return {
            'characters': self.characters,
            'statements': self.statements,
            'solution': self.solution.copy()
        }
    
    def _generate_statements(self) -> List[Tuple[str, str]]:
        """Generate statements consistent with the solution."""
        statements = []
        
        # Each character makes 1-2 statements
        statement_types = [
            self._statement_about_self,
            self._statement_about_other,
            self._statement_about_count,
        ]
        
        for speaker in self.characters:
            num_statements = random.randint(1, 2)
            for _ in range(num_statements):
                statement_func = random.choice(statement_types)
                statement = statement_func(speaker)
                if statement:
                    statements.append((speaker, statement))
        
        return statements
    
    def _statement_about_self(self, speaker: str) -> str:
        """Statement about speaker's own type."""
        is_knight = self.solution[speaker]
        
        if is_knight:
            # Knight tells truth about being knight
            return f"I am a knight"
        else:
            # Knave lies, so claims to be knight
            return f"I am a knight"
    
    def _statement_about_other(self, speaker: str) -> str:
        """Statement about another character."""
        others = [c for c in self.characters if c != speaker]
        if not others:
            return None
            
        target = random.choice(others)
        is_speaker_knight = self.solution[speaker]
        is_target_knight = self.solution[target]
        
        # What would make this statement TRUE?
        claim_target_is_knight = random.choice([True, False])
        
        if is_speaker_knight:
            # Knight tells truth
            if is_target_knight == claim_target_is_knight:
                type_word = "knight" if claim_target_is_knight else "knave"
                return f"{target} is a {type_word}"
        else:
            # Knave lies
            if is_target_knight != claim_target_is_knight:
                type_word = "knight" if claim_target_is_knight else "knave"
                return f"{target} is a {type_word}"
        
        return None
    
    def _statement_about_count(self, speaker: str) -> str:
        """Statement about how many knights/knaves there are."""
        is_speaker_knight = self.solution[speaker]
        actual_knight_count = sum(1 for v in self.solution.values() if v)
        
        # Generate a claim about the count
        claimed_count = random.randint(0, self.num_characters)
        
        if is_speaker_knight:
            # Knight tells truth
            if claimed_count == actual_knight_count:
                return f"There are exactly {claimed_count} knights among us"
        else:
            # Knave lies
            if claimed_count != actual_knight_count:
                return f"There are exactly {claimed_count} knights among us"
        
        return None
    
    def verify_solution(self, proposed_solution: Dict[str, bool]) -> bool:
        """Check if a proposed solution satisfies all statements."""
        for speaker, statement in self.statements:
            is_speaker_knight = proposed_solution[speaker]
            statement_is_true = self._evaluate_statement(statement, proposed_solution)
            
            # Knight speaks truth, Knave lies
            if is_speaker_knight and not statement_is_true:
                return False
            if not is_speaker_knight and statement_is_true:
                return False
        
        return True
    
    def _evaluate_statement(self, statement: str, solution: Dict[str, bool]) -> bool:
        """Determine if a statement is true given a solution."""
        statement = statement.lower()
        
        # "I am a knight"
        if "i am a knight" in statement:
            # Can't evaluate without context of who's speaking
            # This is handled in verify_solution
            return True  # Placeholder
        
        # "X is a knight/knave"
        for char in self.characters:
            if f"{char.lower()} is a knight" in statement:
                return solution[char]
            if f"{char.lower()} is a knave" in statement:
                return not solution[char]
        
        # "There are exactly N knights"
        if "there are exactly" in statement and "knights" in statement:
            try:
                import re
                match = re.search(r'exactly (\d+)', statement)
                if match:
                    claimed_count = int(match.group(1))
                    actual_count = sum(1 for v in solution.values() if v)
                    return claimed_count == actual_count
            except:
                pass
        
        return False
    
    def get_all_solutions(self) -> List[Dict[str, bool]]:
        """Find all valid solutions to the puzzle."""
        valid_solutions = []
        
        # Try all possible assignments
        for assignment in itertools.product([True, False], repeat=self.num_characters):
            solution_dict = {char: val for char, val in zip(self.characters, assignment)}
            if self.verify_solution_complete(solution_dict):
                valid_solutions.append(solution_dict)
        
        return valid_solutions
    
    def verify_solution_complete(self, proposed_solution: Dict[str, bool]) -> bool:
        """Complete verification of solution."""
        for speaker, statement in self.statements:
            is_speaker_knight = proposed_solution[speaker]
            
            # Evaluate statement truth
            if "i am a knight" in statement.lower():
                statement_is_true = is_speaker_knight
            else:
                statement_is_true = self._evaluate_statement(statement, proposed_solution)
            
            # Check consistency
            if is_speaker_knight and not statement_is_true:
                return False
            if not is_speaker_knight and statement_is_true:
                return False
        
        return True
    
    def format_puzzle(self) -> str:
        """Return puzzle as readable text."""
        text = f"There are {self.num_characters} people: {', '.join(self.characters)}.\n"
        text += "Each is either a Knight (always tells truth) or a Knave (always lies).\n\n"
        text += "Statements:\n"
        for speaker, statement in self.statements:
            text += f"  {speaker} says: \"{statement}\"\n"
        text += "\nQuestion: Who is a Knight and who is a Knave?"
        return text


def generate_puzzles(count: int = 10, num_characters: int = 3) -> List[Dict]:
    """Generate multiple puzzles."""
    puzzles = []
    attempts = 0
    max_attempts = count * 10
    
    while len(puzzles) < count and attempts < max_attempts:
        attempts += 1
        puzzle = LogicPuzzle(num_characters)
        puzzle_data = puzzle.generate()
        
        # Verify puzzle has unique solution
        all_solutions = puzzle.get_all_solutions()
        if len(all_solutions) == 1:
            puzzles.append({
                'puzzle': puzzle,
                'data': puzzle_data,
                'text': puzzle.format_puzzle()
            })
    
    return puzzles


if __name__ == "__main__":
    # Test the generator
    print("Generating test puzzles...\n")
    puzzles = generate_puzzles(count=3, num_characters=3)
    
    for i, p in enumerate(puzzles):
        print(f"=== PUZZLE {i+1} ===")
        print(p['text'])
        print(f"\nSolution: {p['data']['solution']}")
        print(f"Valid solutions: {len(p['puzzle'].get_all_solutions())}")
        print("\n")
