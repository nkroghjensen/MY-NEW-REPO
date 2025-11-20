"""
gradcam.py
This implements the standard Grad-CAM (Gradient-weighted Class Activation Mapping),
the original method from Selvaraju et al. (2017).

Grad-CAM utilities for explaining ResNet-18 models
(both pretrained and custom implementations).

This module is designed to:
- Attach hooks to the last convolutional layer.
- Compute a class-specific Grad-CAM heatmap.
- Provide small helpers to preprocess an image and create an overlay.

This can be reused both in:
- Offline analysis scripts (e.g. a Grad-CAM demo or test.py)
- Streamlit app (app.py).
"""

from typing import Tuple, Optional

import os
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

import config_data
import config_eval
import models


#______________________________________________________________________________________________________________________
#
# Helper: choose target layer for Grad-CAM (last conv layer in ResNet-18)
#______________________________________________________________________________________________________________________

def get_last_conv_layer(model: nn.Module) -> nn.Module:
    """
    Try to return the last convolutional layer in a ResNet-18 style model.

    Works for:
    - torchvision.models.resnet18
    - CustomResNet18 implemented with layer1..layer4.
    """
    if hasattr(model, "layer4"):
        layer4 = model.layer4
        if isinstance(layer4, nn.Sequential):
            # Take the last BasicBlock and its second conv, if available
            last_block = layer4[-1]
            if hasattr(last_block, "conv2"):
                return last_block.conv2
        # Fallback: just use layer4 as a whole
        return layer4

    raise ValueError("Could not find a suitable last conv layer for Grad-CAM.")


#______________________________________________________________________________________________________________________
#
# Grad-CAM core class
#______________________________________________________________________________________________________________________

class GradCAM:
    """
    Compute Grad-CAM heatmaps for a given model and target layer.

    Usage:
        model = models.build_model_from_config()
        model.load_state_dict(torch.load(...))
        model.to(config_data.DEVICE).eval()

        target_layer = get_last_conv_layer(model)
        gradcam = GradCAM(model, target_layer)

        heatmap, predicted_class = gradcam(input_tensor)
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer

        self.activations = None   # feature maps from forward pass
        self.gradients = None     # gradients from backward pass

        self._register_hooks()

    def _register_hooks(self) -> None:
        # Save feature maps during forward pass
        def forward_hook(module, inp, out):
            # out: (N, C, H, W)
            self.activations = out.detach()

        # Save gradients during backward pass
        def backward_hook(module, grad_input, grad_output):
            # grad_output is a tuple; grad_output[0]: (N, C, H, W)
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        # full backward hook is safest for newer PyTorch
        self.target_layer.register_full_backward_hook(backward_hook)

    def __call__(
        self,
        input_tensor: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, int]:
        """
        Compute a Grad-CAM heatmap for a single input image.

        Args:
            input_tensor: Tensor of shape (1, 3, H, W) already on correct device.
            class_idx: If None, uses model's predicted class (argmax).

        Returns:
            heatmap: 2D numpy array in [0, 1] with shape (H, W) at feature-map resolution.
            class_idx: The class index used for explanation.
        """
        self.model.zero_grad()

        # Forward pass
        logits = self.model(input_tensor)  # shape (1, num_classes)

        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        # Select the logit for the target class and backprop through it
        score = logits[:, class_idx]
        score.backward()

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Gradients or activations not captured. "
                               "Check that hooks are registered correctly.")

        # gradients: (1, C, H, W), activations: (1, C, H, W)
        gradients = self.gradients
        activations = self.activations

        # Global average pooling over spatial dims to get weights per channel
        # shape (1, C, 1, 1)
        weights = gradients.mean(dim=(2, 3), keepdim=True)

        # Weighted combination of feature maps
        cam = (weights * activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)

        # Apply ReLU as in Grad-CAM paper
        cam = F.relu(cam)

        # Remove batch/channel dims and convert to numpy
        cam = cam[0, 0].cpu().numpy()

        # Normalize to [0, 1]
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        return cam, class_idx


#______________________________________________________________________________________________________________________
#
# Image preprocessing and heatmap overlay helpers
#______________________________________________________________________________________________________________________

def get_preprocess_transform() -> transforms.Compose:
    """
    Preprocessing matching your training pipeline:
    - Resize to config_data.IMAGE_SIZE
    - Convert to tensor
    - Normalize with ImageNet stats (config_data.MEAN, config_data.STD)
    """
    return transforms.Compose([
        transforms.Resize((config_data.IMAGE_SIZE, config_data.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config_data.MEAN, std=config_data.STD),
    ])


def preprocess_image(image_path: str, device: str) -> Tuple[torch.Tensor, Image.Image]:
    """
    Load an image from disk and preprocess it for the model.

    Returns:
        input_tensor: shape (1, 3, H, W) on the given device.
        original_pil: resized PIL image in RGB, useful for visualization.
    """
    pil_img = Image.open(image_path).convert("RGB")
    transform = get_preprocess_transform()
    tensor = transform(pil_img).unsqueeze(0).to(device)  # add batch dimension
    return tensor, pil_img


def overlay_heatmap_on_image(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.4
) -> Image.Image:
    """
    Create an RGB overlay of a Grad-CAM heatmap on top of a PIL image.

    Args:
        image: PIL.Image in RGB.
        heatmap: 2D numpy array in [0, 1].
        alpha: blending factor between 0 and 1.

    Returns:
        overlay: PIL.Image with heatmap overlay.
    """
    import matplotlib.cm as cm

    # Resize heatmap to match image size
    heatmap_resized = Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
        image.size, resample=Image.BILINEAR
    )
    heatmap_np = np.array(heatmap_resized) / 255.0  # back to [0, 1]

    # Apply jet colormap (returns RGBA in [0, 1])
    colormap = cm.get_cmap("jet")
    colored = colormap(heatmap_np)[..., :3]  # drop alpha

    colored = (colored * 255).astype(np.uint8)
    colored_img = Image.fromarray(colored)

    # Blend with original image
    img_np = np.array(image).astype(np.float32)
    colored_np = colored.astype(np.float32)

    overlay_np = (1.0 - alpha) * img_np + alpha * colored_np
    overlay_np = np.clip(overlay_np, 0, 255).astype(np.uint8)

    return Image.fromarray(overlay_np)


#______________________________________________________________________________________________________________________
#
# Convenience: small CLI example (optional)
#______________________________________________________________________________________________________________________

def load_trained_model(checkpoint_name: Optional[str] = None) -> nn.Module:
    """
    Build a model from config_model.MODEL_TYPE and load weights from SAVE_DIR.
    
    If checkpoint_name is None, uses the same naming scheme as train.py and test.py:
    {MODEL_TYPE}_{MODEL_SAVE_NAME} (e.g., "resnet_pretrained_model.pth")
    
    Args:
        checkpoint_name: Optional custom checkpoint filename. If None, uses default naming.
    """
    model = models.build_model_from_config()
    model.to(config_data.DEVICE)

    # Use same naming pattern as train.py and test.py when checkpoint_name is None
    if checkpoint_name is None:
        ckpt_name = f"{config_model.MODEL_TYPE}_{config_eval.MODEL_SAVE_NAME}"
    else:
        ckpt_name = checkpoint_name
    ckpt_path = os.path.join(config_eval.SAVE_DIR, ckpt_name)

    state_dict = torch.load(ckpt_path, map_location=config_data.DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    return model


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Grad-CAM demo for one image.")
    parser.add_argument("--image", type=str, required=True,
                        help="Path to input image.")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Optional checkpoint filename (in SAVE_DIR).")
    args = parser.parse_args()

    # 1) Load model
    model = load_trained_model(checkpoint_name=args.checkpoint)

    # 2) Prepare Grad-CAM object
    target_layer = get_last_conv_layer(model)
    gradcam = GradCAM(model, target_layer)

    # 3) Preprocess image
    input_tensor, pil_img = preprocess_image(args.image, config_data.DEVICE)

    # 4) Compute heatmap
    heatmap, class_idx = gradcam(input_tensor)
    print(f"Explained class index: {class_idx}")

    # 5) Create overlay for visualization
    overlay = overlay_heatmap_on_image(pil_img, heatmap, alpha=0.4)

    # 6) Save results
    os.makedirs(config_eval.SAVE_DIR, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.image))[0]
    heatmap_path = os.path.join(config_eval.SAVE_DIR, f"{base}_gradcam_overlay.png")
    overlay.save(heatmap_path)
    print(f"Saved Grad-CAM overlay to: {heatmap_path}")
