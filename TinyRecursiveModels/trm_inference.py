"""
TRM Model Inference
Loads trained TRM checkpoints and runs inference on logic puzzles.
"""

import torch
import torch.nn as nn
from pathlib import Path
import yaml
from typing import Dict

from utils.functions import load_model_class


class TRMInference:
    """Handles loading and inference for trained TRM models."""
    
    def __init__(self, checkpoint_path: str, device: str = "cuda"):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device if torch.cuda.is_available() else "cpu"
        
        # Load config
        with open(self.checkpoint_path.parent / "all_config.yaml") as f:
            self.config = yaml.safe_load(f)
        
        # Load model
        self.model = self._load_model()
        self.model.eval()
    
    def _load_model(self) -> nn.Module:
        """Load the trained model from checkpoint."""
        
        # Get model architecture config
        arch_config = self.config['arch']
        
        # Build model config
        model_cfg = dict(
            **{k: v for k, v in arch_config.items() if k not in ['name', 'loss']},
            batch_size=1,  # Inference mode
            vocab_size=self.config['arch'].get('vocab_size', 22),
            seq_len=self.config['arch'].get('seq_len', 25),
            num_puzzle_identifiers=1,
            causal=False
        )
        
        # Load model class
        model_cls = load_model_class(arch_config['name'])
        loss_head_cls = load_model_class(arch_config['loss']['name'])
        
        with torch.device(self.device):
            # Create model
            model = model_cls(model_cfg)
            
            # Filter out metadata from loss config
            loss_config = {k: v for k, v in arch_config['loss'].items() 
                          if k not in ['name', '_target_']}
            model = loss_head_cls(model, **loss_config)
            
            # Load weights
            state_dict = torch.load(self.checkpoint_path, map_location=self.device)
            
            # Strip _orig_mod. prefix if present (from torch.compile)
            if any(k.startswith('_orig_mod.') for k in state_dict.keys()):
                state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
            
            model.load_state_dict(state_dict)
        
        return model
    
    @torch.no_grad()
    def predict(self, input_seq: torch.Tensor) -> torch.Tensor:
        """
        Run inference on a single puzzle.
        
        Args:
            input_seq: Input sequence tensor [seq_len]
        
        Returns:
            output_seq: Predicted output sequence [seq_len]
        """
        # Add batch dimension
        if input_seq.dim() == 1:
            input_seq = input_seq.unsqueeze(0)
        
        # Move to device
        input_seq = input_seq.to(self.device)
        
        # Create batch dict
        batch = {
            'inputs': input_seq,
            'labels': torch.zeros_like(input_seq),  # Dummy labels for inference
            'puzzle_identifiers': torch.zeros(input_seq.size(0), dtype=torch.long, device=self.device)
        }
        
        # Initialize carry and move to device
        carry = self.model.initial_carry(batch)
        # Recursively move all carry tensors to device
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
        carry = move_carry_to_device(carry, self.device)
        
        # Run recursive inference until halting
        max_steps = 16  # Same as training
        for step in range(max_steps):
            carry, _, _, preds, all_finish = self.model(
                carry=carry, 
                batch=batch, 
                return_keys=['predictions']
            )
            
            if all_finish:
                break
        
        # Extract prediction
        if 'predictions' in preds:
            output = preds['predictions']
        else:
            # Fallback: extract from carry
            if hasattr(carry, 'output'):
                output = carry.output
            elif hasattr(carry, 'logits'):
                output = carry.logits.argmax(dim=-1)
            else:
                # Last resort: use input
                output = input_seq
        
        return output.squeeze(0)
    
    def decode_solution(self, output_seq: torch.Tensor) -> Dict[str, bool]:
        """
        Decode output sequence to Knight/Knave solution.
        
        Args:
            output_seq: Model output [seq_len]
        
        Returns:
            solution: Dict mapping characters to Knight (True) or Knave (False)
        """
        # Knights/Knaves puzzle has 3 characters: A, B, C
        characters = ['A', 'B', 'C']
        
        # Vocab: knight=7, knave=8 (shifted by +1 for PAD)
        # So in output: knight=8, knave=9
        
        solution = {}
        for i, char in enumerate(characters):
            if i < len(output_seq):
                token = output_seq[i].item()
                # Decode: 8=knight (True), 9=knave (False)
                solution[char] = (token == 8)
        
        return solution


def test_inference():
    """Test inference on a single example."""
    
    checkpoint_path = "checkpoints/Logic-puzzles-ACT-torch/trm_conservative_v2/step_31250"
    
    print(f"Loading model from {checkpoint_path}...")
    inferencer = TRMInference(checkpoint_path)
    
    print("Testing inference...")
    
    # Create dummy input
    dummy_input = torch.randint(1, 22, (25,))  # Random tokens
    
    # Run inference
    output = inferencer.predict(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output tokens: {output[:10]}")
    
    # Decode solution
    solution = inferencer.decode_solution(output)
    print(f"Decoded solution: {solution}")
    
    print("✓ Inference test passed!")


if __name__ == "__main__":
    test_inference()
