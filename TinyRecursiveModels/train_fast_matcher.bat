@echo off
REM Train Fast Pattern Matcher - Quick heuristics
echo Training Fast Pattern Matcher (quick intuitive decisions)...
set WANDB_MODE=disabled
set TORCH_COMPILE_DISABLE=1
python pretrain.py arch=trm_fast_matcher +run_name=fast_matcher data_paths=[data/logic-puzzles] epochs=500 eval_interval=100
