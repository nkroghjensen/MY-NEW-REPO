"""
Script to analyze trained models: pretrained and custom ResNet-18.
NOTE: This file is completly made with AI.
- intensionally prompted analyse the first, grad-CAM layer, and last trained layer 
and print the weight statistics for each layer, and the FLOPS.
- intensionally prompt to calculate the FLOPS and print the result.
- intensionally prompt to print the parameters.
- Intensionally prompted to use my config_data and config_model modules.

This script:
1. Loads the trained pretrained model
2. Loads the trained custom model
3. Calculates number of parameters
4. Calculates FLOPS (floating point operations)
5. Prints weight values (mean/std) for the first trained layer (conv1)
6. Prints weight values (mean/std) for the last trained layer (fc/classifier)
7. Outputs everything in a clean format
"""

import torch
from torch import nn
import config_data
import config_model
import models

# Paths to trained model checkpoints
PRETRAINED_CHECKPOINT = "resultat/resnet_pretrained_model.pth"
CUSTOM_CHECKPOINT = "resultat/resnet_custom_model.pth"

# Try to import thop for FLOPS calculation
try:
    from thop import profile, clever_format
    THOP_AVAILABLE = True
except ImportError:
    THOP_AVAILABLE = False
    print("Warning: 'thop' library not found. FLOPS calculation will be skipped.")
    print("Install it with: pip install thop")


def count_all_parameters(model: nn.Module) -> int:
    """
    Count all parameters (including frozen ones) in the model.
    """
    return sum(p.numel() for p in model.parameters())


def calculate_flops(model: nn.Module, input_size: tuple = (1, 3, 224, 224)) -> float:
    """
    Calculate FLOPS (Floating Point Operations) for the model.
    
    FLOPS measures computational complexity, how many operations the model
    needs to process one image. Lower FLOPS means faster inference.
    
    Args:
        model: The neural network model
        input_size: Input tensor shape (batch, channels, height, width)
    
    Returns:
        FLOPS as a float (will be formatted later).
    """
    if not THOP_AVAILABLE:
        return None
    
    # Create a dummy input tensor with the specified size
    dummy_input = torch.randn(input_size).to(config_data.DEVICE)
    
    # Set model to evaluation mode (no dropout, batch norm uses running stats)
    model.eval()
    
    # Calculate FLOPS using thop
    # Note: thop.profile returns (flops, params) tuple
    with torch.no_grad():
        try:
            # thop.profile returns a tuple: (flops, params)
            result = profile(model, inputs=(dummy_input,), verbose=False)
            # Extract flops from the result
            if isinstance(result, (tuple, list)) and len(result) >= 1:
                flops = result[0]
            else:
                flops = result
        except ValueError as e:
            # Handle "too many values to unpack" error
            # This might happen with different thop versions
            print(f"  Error: {e}")
            return None
        except Exception as e:
            print(f"  Error calculating FLOPS: {e}")
            return None
    
    return flops


def get_first_trained_layer(model: nn.Module) -> nn.Module:
    """
    Find the first layer in the model that has trainable parameters.
    
    For ResNet models, this is the first convolutional layer (conv1).
    This layer processes the input image and extracts initial features.
    
    Returns:
        The first layer module with trainable parameters
    """
    for module in model.modules():
        # Skip the model itself and non-leaf modules
        if module is model:
            continue
        
        # Check if this module has parameters and they are trainable
        has_trainable_params = False
        for param in module.parameters(recurse=False):
            if param.requires_grad:
                has_trainable_params = True
                break
        
        # If it's a leaf module (not a container) with trainable params, return it
        if has_trainable_params and len(list(module.children())) == 0:
            return module
    
    # Fallback: return the first module with parameters
    for module in model.modules():
        if module is model:
            continue
        if len(list(module.parameters(recurse=False))) > 0:
            return module
    
    return None


def get_last_trained_layer(model: nn.Module) -> nn.Module:
    """
    Find the last layer in the model that has trainable parameters.
    
    For ResNet models, this is typically the fully connected classifier layer (fc).
    This layer makes the final classification decision (horse vs zebra).
    Analyzing this layer shows if the model learned to distinguish between classes.
    
    Returns:
        The last layer module with trainable parameters
    """
    last_layer = None
    
    # Iterate through all modules and find the last one with trainable parameters
    for module in model.modules():
        # Skip the model itself
        if module is model:
            continue
        
        # Check if this module has trainable parameters
        has_trainable_params = False
        for param in module.parameters(recurse=False):
            if param.requires_grad:
                has_trainable_params = True
                break
        
        # If it's a leaf module (not a container) with trainable params, save it
        if has_trainable_params and len(list(module.children())) == 0:
            last_layer = module
    
    # If we didn't find one, try to get the FC layer directly (common in ResNet)
    if last_layer is None:
        if hasattr(model, 'fc'):
            return model.fc
        elif hasattr(model, 'classifier'):
            return model.classifier
    
    return last_layer


def get_gradcam_layer(model: nn.Module) -> nn.Module:
    """
    Find the layer used by Grad-CAM for visualization.
    
    For ResNet-18, this is the second convolution in the final BasicBlock of layer4
    (layer4[-1].conv2). This layer contains the highest-level feature representations
    before classification and is used by Grad-CAM to generate heatmaps.
    
    Returns:
        The Grad-CAM target layer (last convolutional layer)
    """
    if hasattr(model, "layer4"):
        layer4 = model.layer4
        if isinstance(layer4, nn.Sequential):
            # Take the last BasicBlock and its second conv
            last_block = layer4[-1]
            if hasattr(last_block, "conv2"):
                return last_block.conv2
        # Fallback: just use layer4 as a whole
        return layer4
    
    return None


def get_layer_weight_stats(layer: nn.Module) -> dict:
    """
    Calculate mean and standard deviation of weights for a given layer.
    
    These statistics help understand the distribution of learned weights.
    Mean tells us the average weight value, std tells us how spread out they are.
    
    Returns:
        Dictionary with 'mean' and 'std' values
    """
    # Get all weight parameters from the layer
    weights = []
    for param in layer.parameters():
        if param.requires_grad:
            # Flatten the weight tensor to get all values
            weights.append(param.data.cpu().flatten())
    
    if len(weights) == 0:
        return {"mean": None, "std": None}
    
    # Concatenate all weight tensors
    all_weights = torch.cat(weights)
    
    mean = all_weights.mean().item()
    std = all_weights.std().item()
    
    return {"mean": mean, "std": std}


def load_model(model_type: str, checkpoint_path: str) -> nn.Module:
    """
    Load a model from checkpoint file.
    
    Args:
        model_type: Either "resnet_pretrained" or "resnet_custom"
        checkpoint_path: Path to the saved model weights file
    
    Returns:
        Loaded model in evaluation mode
    """
    # Temporarily change model type in config to build the right model
    old_model_type = config_model.MODEL_TYPE
    config_model.MODEL_TYPE = model_type
    
    # Build the model architecture
    model = models.build_model_from_config()
    
    # Restore original model type
    config_model.MODEL_TYPE = old_model_type
    
    # Load the trained weights from checkpoint
    state_dict = torch.load(checkpoint_path, map_location=config_data.DEVICE)
    model.load_state_dict(state_dict)
    
    # Move model to the correct device (GPU or CPU)
    model = model.to(config_data.DEVICE)
    
    # Set to evaluation mode (no training behavior like dropout)
    model.eval()
    
    return model


def analyze_model(model: nn.Module, model_name: str) -> dict:
    """
    Perform complete analysis on a model.
    
    This function calculates all metrics and statistics for a given model.
    
    Returns:
        Dictionary containing all analysis results
    """
    print(f"\n{'='*60}")
    print(f"Analyzing: {model_name}")
    print(f"{'='*60}")
    
    # Count parameters
    # Reuse the helper function from models.py to avoid code duplication
    trainable_params = models.count_trainable_parameters(model)
    total_params = count_all_parameters(model)
    
    print(f"\nParameters:")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Total parameters: {total_params:,}")
    
    # Calculate FLOPS
    print(f"\nFLOPS Calculation:")
    if THOP_AVAILABLE:
        try:
            flops = calculate_flops(model, input_size=(1, 3, config_data.IMAGE_SIZE, config_data.IMAGE_SIZE))
            if flops is not None:
                # Format FLOPS in a readable way (e.g., 1.8G for 1.8 billion)
                # clever_format returns a tuple, extract the formatted string
                formatted_result = clever_format([flops], "%.3f")
                if isinstance(formatted_result, tuple):
                    flops_formatted = formatted_result[0]
                else:
                    flops_formatted = formatted_result
                print(f"  FLOPS: {flops_formatted}")
            else:
                print(f"  FLOPS: Could not calculate")
        except Exception as e:
            print(f"  FLOPS: Error - {e}")
            flops = None
    else:
        print(f"  FLOPS: Not available (install 'thop' library)")
        flops = None
    
    # Get first trained layer and its weight statistics
    print(f"\nFirst Trained Layer Analysis (conv1):")
    first_layer = get_first_trained_layer(model)
    
    if first_layer is not None:
        first_layer_name = type(first_layer).__name__
        print(f"  Layer type: {first_layer_name}")
        
        # Get weight statistics
        first_stats = get_layer_weight_stats(first_layer)
        
        if first_stats["mean"] is not None:
            print(f"  Weight mean: {first_stats['mean']:.6f}")
            print(f"  Weight std:  {first_stats['std']:.6f}")
        else:
            print(f"  No trainable weights found in this layer")
    else:
        print(f"  Could not find first trained layer")
        first_layer_name = None
        first_stats = {"mean": None, "std": None}
    
    # Get last trained layer (FC/classifier) and its weight statistics
    print(f"\nLast Trained Layer Analysis (fc/classifier):")
    last_layer = get_last_trained_layer(model)
    
    if last_layer is not None:
        last_layer_name = type(last_layer).__name__
        print(f"  Layer type: {last_layer_name}")
        
        # Get weight statistics
        last_stats = get_layer_weight_stats(last_layer)
        
        if last_stats["mean"] is not None:
            print(f"  Weight mean: {last_stats['mean']:.6f}")
            print(f"  Weight std:  {last_stats['std']:.6f}")
        else:
            print(f"  No trainable weights found in this layer")
    else:
        print(f"  Could not find last trained layer")
        last_layer_name = None
        last_stats = {"mean": None, "std": None}
    
    # Get Grad-CAM layer and its weight statistics
    print(f"\nGrad-CAM Layer Analysis (layer4[-1].conv2):")
    gradcam_layer = get_gradcam_layer(model)
    
    if gradcam_layer is not None:
        gradcam_layer_name = type(gradcam_layer).__name__
        print(f"  Layer type: {gradcam_layer_name}")
        
        # Get weight statistics
        gradcam_stats = get_layer_weight_stats(gradcam_layer)
        
        if gradcam_stats["mean"] is not None:
            print(f"  Weight mean: {gradcam_stats['mean']:.6f}")
            print(f"  Weight std:  {gradcam_stats['std']:.6f}")
        else:
            print(f"  No trainable weights found in this layer")
    else:
        print(f"  Could not find Grad-CAM layer")
        gradcam_layer_name = None
        gradcam_stats = {"mean": None, "std": None}
    
    return {
        "model_name": model_name,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "flops": flops,
        "first_layer_type": first_layer_name if first_layer else None,
        "first_weight_mean": first_stats["mean"],
        "first_weight_std": first_stats["std"],
        "last_layer_type": last_layer_name if last_layer else None,
        "last_weight_mean": last_stats["mean"],
        "last_weight_std": last_stats["std"],
        "gradcam_layer_type": gradcam_layer_name if gradcam_layer else None,
        "gradcam_weight_mean": gradcam_stats["mean"],
        "gradcam_weight_std": gradcam_stats["std"]
    }


def main():
    """
    Main function that runs the complete analysis on both models.
    """
    print("="*60)
    print("Model Analysis Script")
    print("="*60)
    print(f"Device: {config_data.DEVICE}")
    print(f"Input image size: {config_data.IMAGE_SIZE}x{config_data.IMAGE_SIZE}")
    
    results = {}
    
    # Analyze pretrained model
    try:
        print(f"\nLoading pretrained model from: {PRETRAINED_CHECKPOINT}")
        pretrained_model = load_model("resnet_pretrained", PRETRAINED_CHECKPOINT)
        results["pretrained"] = analyze_model(pretrained_model, "Pretrained ResNet-18")
    except FileNotFoundError:
        print(f"\nError: Could not find pretrained model at {PRETRAINED_CHECKPOINT}")
        print("Skipping pretrained model analysis.")
    except Exception as e:
        print(f"\nError loading pretrained model: {e}")
        print("Skipping pretrained model analysis.")
    
    # Analyze custom model
    try:
        print(f"\nLoading custom model from: {CUSTOM_CHECKPOINT}")
        custom_model = load_model("resnet_custom", CUSTOM_CHECKPOINT)
        results["custom"] = analyze_model(custom_model, "Custom ResNet-18")
    except FileNotFoundError:
        print(f"\nError: Could not find custom model at {CUSTOM_CHECKPOINT}")
        print("Skipping custom model analysis.")
    except Exception as e:
        print(f"\nError loading custom model: {e}")
        print("Skipping custom model analysis.")
    
    # Print summary comparison
    print(f"\n{'='*60}")
    print("Summary Comparison")
    print(f"{'='*60}")
    
    if "pretrained" in results and "custom" in results:
        p = results["pretrained"]
        c = results["custom"]
        
        print(f"\nParameters:")
        print(f"  Pretrained: {p['trainable_params']:,}")
        print(f"  Custom:     {c['trainable_params']:,}")
        print(f"  Difference: {abs(p['trainable_params'] - c['trainable_params']):,}")
        
        if p["flops"] is not None and c["flops"] is not None and THOP_AVAILABLE:
            print(f"\nFLOPS:")
            try:
                p_result = clever_format([p["flops"]], "%.3f")
                c_result = clever_format([c["flops"]], "%.3f")
                p_flops = p_result[0] if isinstance(p_result, tuple) else p_result
                c_flops = c_result[0] if isinstance(c_result, tuple) else c_result
                print(f"  Pretrained: {p_flops}")
                print(f"  Custom:     {c_flops}")
            except Exception as e:
                print(f"  Error formatting FLOPS: {e}")
        
        print(f"\nFirst Layer (conv1) Weight Statistics:")
        if p["first_weight_mean"] is not None:
            print(f"  Pretrained - Mean: {p['first_weight_mean']:.6f}, Std: {p['first_weight_std']:.6f}")
        if c["first_weight_mean"] is not None:
            print(f"  Custom     - Mean: {c['first_weight_mean']:.6f}, Std: {c['first_weight_std']:.6f}")
        
        print(f"\nLast Layer (fc/classifier) Weight Statistics:")
        if p["last_weight_mean"] is not None:
            print(f"  Pretrained - Mean: {p['last_weight_mean']:.6f}, Std: {p['last_weight_std']:.6f}")
        if c["last_weight_mean"] is not None:
            print(f"  Custom     - Mean: {c['last_weight_mean']:.6f}, Std: {c['last_weight_std']:.6f}")
        
        print(f"\nGrad-CAM Layer (layer4[-1].conv2) Weight Statistics:")
        if p["gradcam_weight_mean"] is not None:
            print(f"  Pretrained - Mean: {p['gradcam_weight_mean']:.6f}, Std: {p['gradcam_weight_std']:.6f}")
        if c["gradcam_weight_mean"] is not None:
            print(f"  Custom     - Mean: {c['gradcam_weight_mean']:.6f}, Std: {c['gradcam_weight_std']:.6f}")
    
    print(f"\n{'='*60}")
    print("Analysis Complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

