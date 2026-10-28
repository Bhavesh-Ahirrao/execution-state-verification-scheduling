"""ResNet-18 Model Definition and Execution-State Hook Management.

This module provides an instrumented ResNet-18 architecture tailored for CIFAR-10,
with PyTorch forward hooks for capturing intermediate activations and computing
clean execution-state features without memory leakage.
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class HookedResNet18(nn.Module):
    """ResNet-18 wrapper with intermediate activation capture hooks.

    Attributes:
        num_classes (int): Number of output classes (10 for CIFAR-10).
        cifar_stem (bool): Whether to use a 3x3 stride-1 conv stem without maxpool.
        target_layers (List[str]): Names of layers hooked for state inspection.
    """

    TARGET_LAYERS = ["layer1", "layer2", "layer3", "layer4"]

    def __init__(
        self,
        num_classes: int = 10,
        pretrained: bool = False,
        cifar_stem: bool = True,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.cifar_stem = cifar_stem
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load base resnet18 architecture
        weights = models.ResNet18_Weights.DEFAULT if pretrained and not cifar_stem else None
        self.backbone = models.resnet18(weights=weights)

        # Adapt for CIFAR-10 resolution (32x32) if specified
        if self.cifar_stem:
            self.backbone.conv1 = nn.Conv2d(
                in_channels=3,
                out_channels=64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            )
            self.backbone.maxpool = nn.Identity()

        # Adapt final classification head
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

        # Load pre-trained CIFAR-10 weights if requested or available
        if pretrained and self.cifar_stem:
            import os
            ckpt_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "resnet18_cifar10.pth")
            if os.path.exists(ckpt_path):
                sd = torch.load(ckpt_path, map_location=self.device)
                self.backbone.load_state_dict(sd)

        self.to(self.device)

        # Storage for hooked activations
        self._raw_activations: Dict[str, torch.Tensor] = {}
        self._hook_handles: List[torch.utils.hooks.RemovableHandle] = []
        self._store_raw: bool = False
        self._register_hooks()

    def _hook_fn(self, layer_name: str):
        """Creates a forward hook function for a specified layer."""
        def hook(module: nn.Module, input_t: Tuple[torch.Tensor], output_t: torch.Tensor):
            if self._store_raw:
                # Retain detached activation tensor for ground-truth fault injection
                self._raw_activations[layer_name] = output_t.detach()
        return hook

    def _register_hooks(self) -> None:
        """Registers forward hooks on target residual stages."""
        self._remove_hooks()
        for layer_name in self.TARGET_LAYERS:
            module = getattr(self.backbone, layer_name, None)
            if module is not None:
                handle = module.register_forward_hook(self._hook_fn(layer_name))
                self._hook_handles.append(handle)

    def _remove_hooks(self) -> None:
        """Removes all registered forward hooks."""
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()

    def clear_activations(self) -> None:
        """Clears raw activation cache to free accelerator memory."""
        self._raw_activations.clear()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard forward pass returning output logits."""
        return self.backbone(x)

    def forward_with_features(
        self,
        x: torch.Tensor,
        store_raw: bool = False,
        compute_state_features: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, Dict[str, torch.Tensor]], Optional[Dict[str, torch.Tensor]]]:
        """Forward pass capturing clean execution-state statistics and optional raw tensors.

        Args:
            x (torch.Tensor): Input batch [B, C, H, W].
            store_raw (bool): If True, retains raw intermediate tensors.
            compute_state_features (bool): If True, computes execution-state statistics.

        Returns:
            Tuple containing:
                - logits: Output logits [B, num_classes].
                - state_features: Dict mapping layer_name -> feature_dict for each sample.
                - raw_activations: Dict mapping layer_name -> raw tensor [B, C, H, W] if store_raw is True.
        """
        self.clear_activations()
        self._store_raw = store_raw or compute_state_features

        logits = self.forward(x)

        state_features: Dict[str, Dict[str, torch.Tensor]] = {}
        if compute_state_features:
            for layer_name in self.TARGET_LAYERS:
                act = self._raw_activations.get(layer_name)
                if act is not None:
                    state_features[layer_name] = self.extract_state_features(act)

        raw_acts = dict(self._raw_activations) if store_raw else None

        if not store_raw:
            self.clear_activations()

        return logits, state_features, raw_acts

    def forward_downstream(self, layer_name: str, act: torch.Tensor) -> torch.Tensor:
        """Executes downstream forward pass starting from a specific residual layer's output.

        This provides mathematically exact downstream propagation for ground-truth fault injection
        without redundant re-execution of upstream layers.

        Args:
            layer_name (str): The stage where the activation was captured ('layer1', 'layer2', 'layer3', 'layer4').
            act (torch.Tensor): Intermediate activation tensor [B, C, H, W] (potentially corrupted).

        Returns:
            torch.Tensor: Downstream output logits [B, num_classes].
        """
        out = act
        if layer_name == "layer1":
            out = self.backbone.layer2(out)
            out = self.backbone.layer3(out)
            out = self.backbone.layer4(out)
        elif layer_name == "layer2":
            out = self.backbone.layer3(out)
            out = self.backbone.layer4(out)
        elif layer_name == "layer3":
            out = self.backbone.layer4(out)
        elif layer_name == "layer4":
            pass
        else:
            raise ValueError(f"Unsupported layer_name for downstream forward: {layer_name}")

        out = self.backbone.avgpool(out)
        out = torch.flatten(out, 1)
        logits = self.backbone.fc(out)
        return logits

    @staticmethod
    def extract_state_features(act: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extracts clean execution-state summary features per sample from an activation tensor.

        Args:
            act (torch.Tensor): Intermediate activation [B, C, H, W].

        Returns:
            Dict mapping feature names to per-sample tensors [B]:
                - l2_norm: Normalized L2 norm per sample.
                - variance: Activation variance per sample.
                - sparsity_ratio: Fraction of elements equal to 0 (post-ReLU).
                - max_abs: Peak absolute magnitude in the tensor per sample.
                - saturation_ratio: Fraction of activations exceeding 3.0 standard deviations.
        """
        B = act.shape[0]
        flattened = act.reshape(B, -1)  # [B, N]
        N = flattened.shape[1]

        # Normalized L2 norm per sample
        l2_norm = torch.linalg.norm(flattened, dim=1) / (N ** 0.5)

        # Variance per sample
        variance = torch.var(flattened, dim=1, unbiased=False)

        # Sparsity ratio (fraction of dead/zero activations post-ReLU)
        sparsity_ratio = (flattened == 0).float().sum(dim=1) / N

        # Maximum absolute value per sample
        max_abs = torch.max(torch.abs(flattened), dim=1).values

        # Saturation ratio: values > mean + 3*std
        mean = torch.mean(flattened, dim=1, keepdim=True)
        std = torch.std(flattened, dim=1, keepdim=True) + 1e-7
        saturation_ratio = (flattened > (mean + 3.0 * std)).float().sum(dim=1) / N

        return {
            "clean_activation_l2_norm": l2_norm,
            "clean_activation_variance": variance,
            "clean_activation_sparsity_ratio": sparsity_ratio,
            "clean_activation_max_abs": max_abs,
            "clean_activation_saturation_ratio": saturation_ratio,
        }

    def get_static_features(self) -> Dict[str, Dict[str, float]]:
        """Computes offline static architectural features for each target layer.

        Returns:
            Dict mapping layer name to dictionary of static metrics:
                - layer_depth_index: Normalized depth [0, 1].
                - layer_parameter_count: Total trainable parameters in stage.
                - tensor_element_count: Total activation elements (C * H * W for CIFAR).
                - weight_frobenius_norm: Sum of Frobenius norms of weights in stage.
        """
        static_dict = {}
        total_layers = len(self.TARGET_LAYERS)

        # Reference CIFAR-10 activation shapes for ResNet-18
        element_counts = {
            "layer1": 64 * 32 * 32,
            "layer2": 128 * 16 * 16,
            "layer3": 256 * 8 * 8,
            "layer4": 512 * 4 * 4,
        }

        for idx, layer_name in enumerate(self.TARGET_LAYERS):
            module = getattr(self.backbone, layer_name)
            param_count = sum(p.numel() for p in module.parameters() if p.requires_grad)
            frob_norm = sum(torch.linalg.norm(p).item() for p in module.parameters() if p.dim() >= 2)

            static_dict[layer_name] = {
                "layer_depth_index": float((idx + 1) / total_layers),
                "layer_parameter_count": float(param_count),
                "tensor_element_count": float(element_counts.get(layer_name, 0)),
                "weight_frobenius_norm": float(frob_norm),
            }

        return static_dict

    @staticmethod
    def get_input_features(x: torch.Tensor, logits: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extracts input-level features from input batch and clean forward logits.

        Args:
            x (torch.Tensor): Input batch [B, C, H, W].
            logits (torch.Tensor): Clean output logits [B, K].

        Returns:
            Dict mapping feature names to per-sample tensors [B]:
                - clean_top1_confidence: Max softmax probability.
                - clean_top1_top2_margin: Difference between top-1 and top-2 probabilities.
                - clean_predictive_entropy: Shannon entropy of predicted distribution.
                - input_frobenius_norm: Normalized L2 norm of the raw input.
        """
        probs = F.softmax(logits, dim=1)
        sorted_probs, _ = torch.sort(probs, dim=1, descending=True)

        top1 = sorted_probs[:, 0]
        top2 = sorted_probs[:, 1]
        margin = top1 - top2

        eps = 1e-8
        entropy = -torch.sum(probs * torch.log(probs + eps), dim=1)

        B = x.shape[0]
        flat_x = x.reshape(B, -1)
        input_norm = torch.linalg.norm(flat_x, dim=1) / (flat_x.shape[1] ** 0.5)

        return {
            "clean_top1_confidence": top1,
            "clean_top1_top2_margin": margin,
            "clean_predictive_entropy": entropy,
            "input_frobenius_norm": input_norm,
        }
