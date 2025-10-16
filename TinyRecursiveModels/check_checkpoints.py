"""Check if checkpoint paths exist"""
from pathlib import Path

checkpoint_dir = Path("checkpoints/Logic-puzzles-ACT-torch")
models = ["lateral_thinker", "deep_analyzer", "assumption_challenger", "systematic_decomposer", "fast_matcher"]

print("Checking checkpoint paths...")
print(f"Base directory: {checkpoint_dir.absolute()}")
print(f"Base exists: {checkpoint_dir.exists()}\n")

for name in models:
    path_1300 = checkpoint_dir / name / "step_1300"
    path_31250 = checkpoint_dir / name / "step_31250"
    
    print(f"{name}:")
    print(f"  step_1300:  {path_1300.exists()} - {path_1300}")
    print(f"  step_31250: {path_31250.exists()} - {path_31250}")
