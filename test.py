"""
test.py

Evaluate a trained model on the held-out test set.

Implements:
- Reproducible evaluation (same seed setup as train.py)
- Uses eval_utils for centralized evaluation logic
- Loads the best checkpoint saved by train.py
- Runs inference on the test split (datasets/test)
- Computes and prints:
    * Overall test accuracy
    * Confusion matrix
    * Precision / recall / F1 per class (classification report)
- Optionally logs results + confusion matrix to Weights & Biases

The evaluation pattern (looping over a data iterator, accumulating
correct predictions, etc.) mirrors the style used in "Dive into Deep
Learning" helper utilities such as `evaluate_accuracy_gpu`.
"""

import os
import random

import numpy as np
import torch

import config_data
import config_model
import config_eval
import eval_utils

# Wandb (Weights & Biases) for experiment tracking
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


#_______________________________________________________________________________________
#
# REPRODUCIBILITY
#_______________________________________________________________________________________

def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility.

    Matches the setup from train.py so that training and test runs
    are comparable and deterministic given fixed data.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


#_______________________________________________________________________________________
#
# W&B INITIALISATION
#_______________________________________________________________________________________

def init_wandb_for_test() -> bool:
    """
    Optionally start a Weights & Biases run for evaluation.

    """
    if not config_eval.USE_WANDB:
        return False

    if not WANDB_AVAILABLE:
        print("wandb is not installed. Skipping W&B logging.")
        return False

    if config_eval.WANDB_API_KEY is not None:
        os.environ["WANDB_API_KEY"] = str(config_eval.WANDB_API_KEY)

    wandb.init(
        project=config_eval.WANDB_PROJECT,
        entity=config_eval.WANDB_ENTITY,
        name=f"evaluation_{config_model.MODEL_TYPE}",
        config={
            "stage": "test",
            "model_type": config_model.MODEL_TYPE,
            "batch_size": config_data.BATCH_SIZE,
        },
    )

    return True


#_______________________________________________________________________________________
#
# MAIN
#_______________________________________________________________________________________

def main() -> None:
    print("===== Test evaluation =====")
    print(f"Using device: {config_data.DEVICE}")

    # 1) Reproducibility
    set_seed(config_data.RANDOM_SEED)

    # 2) Data (test loader) - using centralized utility
    test_loader, class_names = eval_utils.build_test_loader()
    num_test_samples = len(test_loader.dataset)
    print(f"Test samples: {num_test_samples}")
    print(f"Detected classes: {class_names}")

    # 3) Optional W&B run
    use_wandb = init_wandb_for_test()

    # 4) Build checkpoint path
    checkpoint_path = os.path.join(
        config_eval.SAVE_DIR,
        f"{config_model.MODEL_TYPE}_{config_eval.MODEL_SAVE_NAME}",
    )

    # 5) Evaluate checkpoint using centralized utility
    results = eval_utils.evaluate_checkpoint(
        checkpoint_path=checkpoint_path,
        model_type=config_model.MODEL_TYPE,
        log_to_wandb=use_wandb,
    )

    # 6) Print results
    print(f"\nTest Accuracy: {results['accuracy'] * 100:.2f}%")

    # 7) Print classification report (formatted nicely)
    print("\nClassification report (per class):")
    from sklearn.metrics import classification_report
    print(
        classification_report(
            results['y_true'],
            results['y_pred'],
            target_names=results['class_names'],
            digits=4,
        )
    )

    # 8) Print confusion matrix (raw values)
    print("Confusion matrix (counts):")
    print(results['confusion_matrix'])

    # 9) Finish W&B run if it was started
    if use_wandb:
        wandb.finish()

    print("\nEvaluation finished.")


if __name__ == "__main__":
    main()
