@echo off
REM Train Systematic Decomposer - Divide and conquer
echo Training Systematic Decomposer (breaks problems into parts)...
set WANDB_MODE=disabled
set TORCH_COMPILE_DISABLE=1
python pretrain.py arch=trm_decomposer +run_name=systematic_decomposer data_paths=[data/logic-puzzles] epochs=500 eval_interval=100
