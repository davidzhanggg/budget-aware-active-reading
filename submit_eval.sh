#!/bin/sh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --partition=Teaching
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=0-04:00:00

cd /home/s2890878/mlpractical/budget_aware_mlp
source /home/s2890878/miniconda3/bin/activate mlp
python interactive_inference.py