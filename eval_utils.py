"""
eval_utils.py

This script is a centralized evaluation that provides reusable functions for building test data loaders, 
loading and evaluating model checkpoints, and computing evaluation metrics 
(accuracy, classification report, confusion matrix).

This script uses the configuration modules: config_data, config_model, config_eval.
"""

import os
from typing import Dict, Tuple, List, Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from sklearn.metrics import classification_report, confusion_matrix

import config_data
import config_model
import config_eval
import models


#__________________________________________________________________________________________________________________
#
# DATA: TEST TRANSFORMS AND DATALOADER
#__________________________________________________________________________________________________________________

def build_eval_transform() -> transforms.Compose:
    """
    Build evaluation transform: resize + tensor + normalization.

    No data augmentation here, I want a clean, unbiased estimate
    of generalisation on the test set.
    """
    return transforms.Compose([
        transforms.Resize((config_data.IMAGE_SIZE, config_data.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config_data.MEAN, std=config_data.STD),
    ])


def build_test_loader() -> Tuple[DataLoader, List[str]]:
    """
    Create DataLoader for the test split and return class names.

    Uses torchvision.datasets.ImageFolder

    Returns:
        test_loader: DataLoader for the test dataset
        class_names: List of class names (e.g., ['hest', 'zebra'])
    """
    if not os.path.isdir(config_data.TEST_DIR):
        raise FileNotFoundError(
            f"Test directory not found: {config_data.TEST_DIR}\n"
            "Make sure your dataset is split into train/val/test."
        )

    eval_transform = build_eval_transform()

    test_dataset = datasets.ImageFolder(
        root=config_data.TEST_DIR,
        transform=eval_transform,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config_data.BATCH_SIZE,
        shuffle=False,
        num_workers=config_data.NUM_WORKERS,
        pin_memory=True,
    )

    class_names = test_dataset.classes  # e.g. ['hest', 'zebra']

    return test_loader, class_names


#__________________________________________________________________________________________________________________
#
# MODEL EVALUATION
#__________________________________________________________________________________________________________________

# Uses a try/finally pattern to temporarily change the model type, ensuring the original config is restored. 
# This allows evaluating different model types without side effects.
# Centralizes evaluation logic and can be reused across different model checkpoints.


def evaluate_checkpoint(
    checkpoint_path: str,
    model_type: str,
    log_to_wandb: bool = False,
) -> Dict[str, Any]:
    """
    Load a model checkpoint and evaluate it on the test set.

    This function:
    1. Temporarily sets config_model.MODEL_TYPE to the specified model_type
    2. Builds the model architecture via models.build_model_from_config()
    3. Loads weights from checkpoint_path
    4. Runs inference on the test set
    5. Computes evaluation metrics

    Args:
        checkpoint_path: Path to the model checkpoint file (.pth)
        model_type: Model type string ("resnet_pretrained" or "resnet_custom")
        log_to_wandb: If True, logs metrics to Weights & Biases (requires W&B to be initialized)

    Returns:
        Dictionary containing:
            - y_true: numpy array of ground-truth labels
            - y_pred: numpy array of predicted labels
            - accuracy: float, overall test accuracy
            - classification_report: dict, classification report (output_dict=True)
            - confusion_matrix: numpy array, confusion matrix
            - class_names: list of class names

    Raises:
        FileNotFoundError: If checkpoint_path does not exist
        ValueError: If model_type is not recognized
    """
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Train the model first with train.py so the weights are saved."
        )

    # Save current model type and temporarily set it
    old_model_type = config_model.MODEL_TYPE
    config_model.MODEL_TYPE = model_type

    try:
        # Build the model architecture
        model = models.build_model_from_config()
        model.to(config_data.DEVICE)

        # Load checkpoint
        state_dict = torch.load(checkpoint_path, map_location=config_data.DEVICE)
        model.load_state_dict(state_dict)
        model.eval()

        print(f"Loaded trained model from: {checkpoint_path}")
        print(f"Evaluating on device: {config_data.DEVICE}")

        # Get test loader
        test_loader, class_names = build_test_loader()

        # Run inference
        all_targets: list[int] = []
        all_preds: list[int] = []

        correct = 0
        total = 0

        model.eval()
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs = inputs.to(config_data.DEVICE)
                targets = targets.to(config_data.DEVICE)

                outputs = model(inputs)
                _, preds = torch.max(outputs, dim=1)

                all_targets.extend(targets.cpu().numpy().tolist())
                all_preds.extend(preds.cpu().numpy().tolist())

                correct += (preds == targets).sum().item()
                total += targets.size(0)

        accuracy = correct / total if total > 0 else 0.0

        # Convert to numpy arrays
        y_true = np.array(all_targets, dtype=np.int64)
        y_pred = np.array(all_preds, dtype=np.int64)

        # Compute metrics
        cm = confusion_matrix(y_true, y_pred)
        clf_report = classification_report(
            y_true,
            y_pred,
            target_names=class_names,
            output_dict=True,
            digits=4,
        )

        results = {
            "y_true": y_true,
            "y_pred": y_pred,
            "accuracy": accuracy,
            "classification_report": clf_report,
            "confusion_matrix": cm,
            "class_names": class_names,
        }

        # Optional W&B logging
        if log_to_wandb:
            try:
                import wandb
                wandb.log({"test_accuracy": accuracy})

                # Log confusion matrix if enabled
                if config_eval.LOG_CONFUSION_MATRIX_WANDB:
                    try:
                        cm_plot = wandb.plot.confusion_matrix(
                            preds=y_pred.tolist(),
                            y_true=y_true.tolist(),
                            class_names=class_names,
                        )
                        wandb.log({"confusion_matrix": cm_plot})
                    except Exception as e:
                        print(f"Could not log W&B confusion matrix: {e}")
            except ImportError:
                print("wandb is not installed. Skipping W&B logging.")
            except Exception as e:
                print(f"Error logging to W&B: {e}")

        return results

    finally:
        # Restore original model type
        config_model.MODEL_TYPE = old_model_type

