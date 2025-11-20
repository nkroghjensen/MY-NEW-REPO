"""
eval.py

Standalone evaluation script for trained model checkpoints.

This script allows to evaluate any trained model checkpoint without
modifying the training code. It uses eval_utils.evaluate_checkpoint()
for centralized evaluation logic.

Usage examples:
    python eval.py --ckpt resultat/resnet_pretrained_model.pth --model_type resnet_pretrained --wandb
    python eval.py --ckpt resultat/resnet_custom_model.pth --model_type resnet_custom --wandb
"""

import argparse
import random

import numpy as np
import torch

import config_data
import config_eval
import eval_utils

# Wandb (Weights & Biases) for experiment tracking
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


#__________________________________________________________________________________________________________________
#
# REPRODUCIBILITY
#__________________________________________________________________________________________________________________

def set_seed(seed: int) -> None:
    """
    Set random seeds for reproducibility.

    Matches the setup from train.py so that evaluation runs
    are comparable and deterministic given fixed data.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


#__________________________________________________________________________________________________________________
#
# W&B INITIALISATION
#__________________________________________________________________________________________________________________

def init_wandb_for_eval(model_type: str) -> bool:
    """
    Optionally start a Weights & Biases run for evaluation.

    Args:
        model_type: Model type string for W&B run name

    Returns:
        True if W&B was successfully initialized, False otherwise
    """
    if not config_eval.USE_WANDB:
        return False

    if not WANDB_AVAILABLE:
        print("wandb is not installed. Skipping W&B logging.")
        return False

    if config_eval.WANDB_API_KEY is not None:
        import os
        os.environ["WANDB_API_KEY"] = str(config_eval.WANDB_API_KEY)

    wandb.init(
        project=config_eval.WANDB_PROJECT,
        entity=config_eval.WANDB_ENTITY,
        name=f"evaluation_{model_type}",
        config={
            "stage": "eval",
            "model_type": model_type,
            "batch_size": config_data.BATCH_SIZE,
        },
    )

    return True


#__________________________________________________________________________________________________________________
#
# MAIN
#__________________________________________________________________________________________________________________

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained model checkpoint on the test set.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=
        """
            Examples:
        python eval.py --ckpt resultat/resnet_pretrained_model.pth --model_type resnet_pretrained --wandb
        python eval.py --ckpt resultat/resnet_custom_model.pth --model_type resnet_custom --wandb
        """,
    )

    parser.add_argument(
        "--ckpt",
        type=str,
        required=True,
        help="Path to the checkpoint .pth file",
    )

    parser.add_argument(
        "--model_type",
        type=str,
        required=True,
        choices=["resnet_pretrained", "resnet_custom"],
        help="Model type: 'resnet_pretrained' or 'resnet_custom'",
    )

    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases logging during evaluation",
    )

    parser.add_argument(
        "--print_report",
        action="store_true",
        help="Pretty-print the full classification report",
    )

    args = parser.parse_args()

    print("===== Model Evaluation =====")
    print(f"Checkpoint: {args.ckpt}")
    print(f"Model type: {args.model_type}")
    print(f"Using device: {config_data.DEVICE}")
    print(f"W&B logging: {'enabled' if args.wandb else 'disabled'}")

    # 1) Reproducibility
    set_seed(config_data.RANDOM_SEED)

    # 2) Optional W&B initialization
    use_wandb = False
    if args.wandb:
        use_wandb = init_wandb_for_eval(args.model_type)

    # 3) Evaluate checkpoint using centralized utility
    try:
        results = eval_utils.evaluate_checkpoint(
            checkpoint_path=args.ckpt,
            model_type=args.model_type,
            log_to_wandb=use_wandb,
        )
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return
    except Exception as e:
        print(f"Error during evaluation: {e}")
        if use_wandb:
            wandb.finish()
        return

    # 4) Extract metrics from classification report
    clf_report = results["classification_report"]
    macro_f1 = clf_report["macro avg"]["f1-score"]
    weighted_f1 = clf_report["weighted avg"]["f1-score"]
    accuracy = results["accuracy"]

    # 5) Print key metrics
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Overall Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro F1:         {macro_f1:.4f}")
    print(f"Weighted F1:      {weighted_f1:.4f}")
    print("=" * 60)

    # 6) Optionally print full classification report
    if args.print_report:
        print("\nClassification Report (per class):")
        print("-" * 60)
        from sklearn.metrics import classification_report
        print(
            classification_report(
                results["y_true"],
                results["y_pred"],
                target_names=results["class_names"],
                digits=4,
            )
        )

    # 7) Print confusion matrix
    print("\nConfusion Matrix (counts):")
    print(results["confusion_matrix"])

    # 8) Finish W&B run if it was started
    if use_wandb:
        wandb.finish()

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()

