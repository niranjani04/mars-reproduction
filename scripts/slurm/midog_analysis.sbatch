#!/bin/bash
#SBATCH --job-name=midog-analysis
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.log
cd ${REPO:-$HOME/mars-repro}/mars && ${UV:-$HOME/.local/bin/uv} run python ../scripts/midog_analysis.py
