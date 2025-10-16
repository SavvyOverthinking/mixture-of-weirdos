@echo off
REM Train Lateral Thinker - Explores unexpected paths
echo Training Lateral Thinker (explores unexpected solutions)...
set WANDB_MODE=disabled
set TORCH_COMPILE_DISABLE=1
python pretrain.py arch=trm_lateral +run_name=lateral_thinker data_paths=[data/logic-puzzles] epochs=500 eval_interval=100
