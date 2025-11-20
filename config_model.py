"""
config_model.py

Model and training hyperparameter configuration:
- Model type selection (pretrained vs custom)
- Training hyperparameters (epochs, learning rate, weight decay)
- Optimizer settings
- Learning rate scheduler settings
- Training progress print frequency

This config is used by train.py and models.py.
"""

#______________________________________________________________________________________________________________________________
#
# MODEL CONFIGURATION
#______________________________________________________________________________________________________________________________

# Selecting which model implementation to use:
# ---"resnet_pretrained"  torchvision ResNet-18 with ImageNet weights (transfer learning)
# ---"resnet_custom"      manually implemented ResNet-18 architecture
MODEL_TYPE = "resnet_custom"


#______________________________________________________________________________________________________________________________
#
# TRAINING HYPERPARAMETERS
#______________________________________________________________________________________________________________________________

# Number of epochs defines how long the model is allowed to train.
# More epochs can improve performance until the model saturates.
NUM_EPOCHS = 50

# The learning rate controls the magnitude of updates to the network parameters.
# A small LR learns slowly but stably; a large LR risks overshooting and unstable training.
LEARNING_RATE = 1e-3

# Weight decay is a regularization technique that penalizes large weights
# to reduce overfitting and encourage the model to learn balanced features.
WEIGHT_DECAY = 1e-4

# Optimizer type: AdamW decouples weight decay from gradient updates,
# resulting in more reliable regularization behaviour.
OPTIMIZER = "adamw"

# Learning rate scheduler reduces the LR when validation performance stagnates.
# Patience defines how long to wait; factor defines the multiplicative reduction.
LR_SCHEDULER = "plateau"
LR_PATIENCE = 3
LR_FACTOR = 0.25

# Controls how often training progress is printed (in batches).
PRINT_FREQUENCY = 10

