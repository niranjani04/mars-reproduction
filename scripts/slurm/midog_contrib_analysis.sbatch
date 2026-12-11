#!/bin/bash
#SBATCH --job-name=midog-contrib-analysis
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.log
cd $HOME/mars-repro/mars && $HOME/.local/bin/uv run python ../scripts/midog_contrib_analysis.py
