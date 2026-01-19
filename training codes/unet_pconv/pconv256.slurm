#!/bin/bash
#SBATCH --job-name=pconv256
#SBATCH --output=logs/pconv256_%j.out
#SBATCH --error=logs/pconv256_%j.err
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00

# 256px model
cd /ceph/project/p3g3/partial_convolution/256

# Kør PyTorch containeren
singularity exec --nv --bind /ceph:/ceph \
  /ceph/container/pytorch/pytorch_25.05.sif \
  python resume_inpainting.py