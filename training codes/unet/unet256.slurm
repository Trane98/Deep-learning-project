#!/bin/bash
#SBATCH --job-name=unet256
#SBATCH --output=logs/unet256_%j.out
#SBATCH --error=logs/unet256_%j.err
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00

# 64px model
cd /ceph/project/p3g3/mobilenet_updated_models_UNet/unet256

# Kør PyTorch containeren
singularity exec --nv --bind /ceph:/ceph \
  /ceph/container/pytorch/pytorch_25.05.sif \
  python resume_inpainting.py

