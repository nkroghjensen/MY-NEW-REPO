"""
config_data.py

Data-related configuration settings:
- Data paths (train/val/test directories)
- Image preprocessing (size, normalization)
- Data augmentation parameters
- DataLoader settings (batch size, num workers)
- Device and reproducibility (random seed)

This config is used by train.py, test.py, and other scripts that load data.
"""

import torch


#______________________________________________________________________________________________________________________________
#
# DATA DIRECTORIES
#______________________________________________________________________________________________________________________________

DATA_DIR = "datasets"
TRAIN_DIR = "datasets/train/"
VALID_DIR = "datasets/val"
TEST_DIR = "datasets/test"  # final evaluation dataset

# Number of classes in the dataset (binary classification: horse vs. zebra)
NUM_CLASSES = 2


#______________________________________________________________________________________________________________________________
#
# IMAGE & DATA AUGMENTATION SETTINGS
#______________________________________________________________________________________________________________________________

# Target input resolution for the model.
# Lower sizes train faster; higher sizes retain more spatial detail.
IMAGE_SIZE = 224

# ImageNet normalization ensures images match the expected distribution
# of pretrained models and stabilizes training.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Data augmentation settings.
# These transforms improve generalization by applying randomised perturbations during training.
# RandomHorizontalFlip: 50% chance of flipping the image horizontally
# RandomRotation: 15 degrees of rotation - a moderate rotation to introduce variety
RANDOM_HORIZONTAL_FLIP = 0.5
RANDOM_ROTATION = 15

# Colour jitter kept conservative to avoid destroying class-critical colour information.
COLOR_JITTER_BRIGHTNESS = 0.1
COLOR_JITTER_CONTRAST = 0.15
COLOR_JITTER_SATURATION = 0.05

#______________________________________________________________________________________________________________________________
#
# DATALOADER SETTINGS
#______________________________________________________________________________________________________________________________

# Batch size determines how many images are processed in each training step.
# Larger batches yield more stable gradient estimates and more reliable accuracy metrics,
# but require more GPU memory. 128 is a practical balance.
BATCH_SIZE = 32

# Number of worker processes used by DataLoader for faster data loading.
NUM_WORKERS = 2


#______________________________________________________________________________________________________________________________
#
# DEVICE & REPRODUCIBILITY
#______________________________________________________________________________________________________________________________

# Device selection. Automatically uses GPU if available; otherwise CPU.
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Random seed ensures fully reproducible training when combined with fixed data and hyperparameters.
RANDOM_SEED = 42

