"""
config_eval.py

Evaluation and experiment tracking configuration:
- Model saving (save directory, model save name)
- Evaluation during training. (Flag)
- Weights & Biases (W&B) settings for experiment tracking

This config is used by train.py, test.py, and other evaluation scripts.
"""

#______________________________________________________________________________________________________________________________
#
# SAVING AND OUTPUT
#______________________________________________________________________________________________________________________________

# Directory where models and results will be saved.
SAVE_DIR = "resultat"

# Base filename for saving model checkpoints.
# The actual saved filename will be prefixed with the model type:
# {MODEL_TYPE}_{MODEL_SAVE_NAME} (e.g., "resnet_pretrained_model.pth")
MODEL_SAVE_NAME = "model.pth"


#______________________________________________________________________________________________________________________________
#
# EVALUATION IN TRAIN
#______________________________________________________________________________________________________________________________

EVALUATE_DURING_TRAINING = True


#______________________________________________________________________________________________________________________________
#
# Weights & Biases
#______________________________________________________________________________________________________________________________

# Enable or disable W&B experiment logging.
USE_WANDB = True

# Because we !NEVER! store real API keys in the config file.
# Leaving this as None. W&B automatically reads the key from the environment:
#     export WANDB_API_KEY="your_secret_key"
WANDB_API_KEY = None

# W&B project metadata.
WANDB_PROJECT = "horses-vs-zebras"
WANDB_ENTITY = None  # (username, WandB) 

# Flag to control logging confusion matrix to W&B.
# When True, logs interactive confusion matrix via wandb.plot.confusion_matrix.
LOG_CONFUSION_MATRIX_WANDB = True

