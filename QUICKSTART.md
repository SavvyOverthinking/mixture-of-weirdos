# Quick Start Guide

Get the Mixture of Weirdos experiment running in 15 minutes.

## Prerequisites

- Python 3.9+
- CUDA-capable GPU (tested on RTX 4090)
- ~30GB disk space

## Installation

```bash
# Clone repository
git clone https://github.com/[your-username]/mixture-of-weirdos.git
cd mixture-of-weirdos

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install PyTorch with CUDA (adjust for your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

## Clone TRM Base Code

```bash
cd TinyRecursiveModels
git clone https://github.com/SamsungSAILMontreal/TinyRecursiveModels.git .
```

## Generate Dataset

```bash
cd TinyRecursiveModels
python dataset/build_logic_puzzle_dataset.py \
  --num-train 2000 \
  --num-test 300 \
  --num-characters 3 \
  --max-attempts-multiplier 20
```

**Output:** Creates `data/logic-puzzles/` with train/test splits

## Train Models

### Option 1: All Models Sequentially (~12 hours)

```bash
# Windows
train_all_clean.bat

# Linux/Mac
bash train_all_clean.sh
```

### Option 2: Single Model for Testing (~2.4 hours)

```bash
python pretrain.py arch=trm_conservative_v2 epochs=500
```

## Evaluate

```bash
python evaluate_mixture_of_weirdos.py
```

**Output:** 
- Terminal: Accuracy comparison, divergence metrics
- File: `results/mixture_of_weirdos_results.json`

## Expected Results

### Experiment 1 (Architectural Diversity)

```
Average divergence: 0.000
Consensus accuracy: ~32.7%
Weirdest accuracy: ~32.7%
```

**Interpretation:** No behavioral diversity despite architectural differences.

### Experiment 2 (Philosophical Diversity)

*(Results pending - check back after running with philosophical configs)*

## Troubleshooting

### CUDA Out of Memory

Reduce batch size in configs:
```yaml
global_batch_size: 16  # Default is 32
```

### Training Too Slow

- Use fewer epochs for testing: `epochs=100`
- Train on subset: modify dataset generation to use fewer puzzles

### Models Not Diverging

This is the expected result for Experiment 1! See `docs/EXPERIMENT_1.md` for analysis.

## Next Steps

1. Review Experiment 1 results in `results/experiment_1/`
2. Read analysis in `docs/EXPERIMENT_1.md`
3. Run Experiment 2 with philosophical configs (coming soon)

## Getting Help

- Check `docs/` for detailed documentation
- Open an issue on GitHub
- Review the conversation history in commit messages

## Citation

```bibtex
@misc{mixture_of_weirdos_2025,
  title={Mixture of Weirdos: Exploring Divergence-Based Selection},
  author={[Your Name]},
  year={2025}
}
```
