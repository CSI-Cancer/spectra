import importlib
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torchvision import models as tv_models

from dataset import INPUT_MODE_UNIVERSAL


def _replace_first_conv_if_needed(module: nn.Module, in_channels: int) -> None:
    conv1 = getattr(module, "conv1", None)
    if not isinstance(conv1, nn.Conv2d):
        return

    if conv1.in_channels == in_channels:
        return

    module.conv1 = nn.Conv2d(
        in_channels=in_channels,
        out_channels=conv1.out_channels,
        kernel_size=conv1.kernel_size,
        stride=conv1.stride,
        padding=conv1.padding,
        dilation=conv1.dilation,
        groups=conv1.groups,
        bias=conv1.bias is not None,
        padding_mode=conv1.padding_mode,
    )


def _import_target(target: str) -> Any:
    if ":" in target:
        module_name, object_name = target.split(":", 1)
    else:
        module_name, object_name = target.rsplit(".", 1)

    module = importlib.import_module(module_name)
    return getattr(module, object_name)


def _infer_feature_dim(encoder: nn.Module) -> int:
    for attr_name in ("feature_dim", "out_dim"):
        value = getattr(encoder, attr_name, None)
        if isinstance(value, int):
            return value

    fc = getattr(encoder, "fc", None)
    if isinstance(fc, nn.Linear):
        return fc.in_features

    classifier = getattr(encoder, "classifier", None)
    if isinstance(classifier, nn.Linear):
        return classifier.in_features

    if isinstance(classifier, nn.Sequential):
        for module in reversed(classifier):
            if isinstance(module, nn.Linear):
                return module.in_features

    raise ValueError(
        "Could not infer feature dimension for custom backbone. "
        "Return (encoder, feature_dim) from your factory or set encoder.feature_dim."
    )


def _strip_classification_head(encoder: nn.Module) -> None:
    if isinstance(getattr(encoder, "fc", None), nn.Linear):
        encoder.fc = nn.Identity()

    classifier = getattr(encoder, "classifier", None)
    if isinstance(classifier, (nn.Linear, nn.Sequential)):
        encoder.classifier = nn.Identity()


def _build_resnet(name: str, in_channels: int) -> Tuple[nn.Module, int]:
    if name == "resnet18":
        encoder = tv_models.resnet18(weights=None)
    elif name == "resnet50":
        encoder = tv_models.resnet50(weights=None)
    else:
        raise ValueError("backbone name must be 'resnet18', 'resnet50', or 'custom'")

    feature_dim = encoder.fc.in_features
    _replace_first_conv_if_needed(encoder, in_channels)
    encoder.fc = nn.Identity()
    return encoder, feature_dim


def build_backbone(
    name: str,
    in_channels: int,
    custom_target: Optional[str] = None,
    custom_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[nn.Module, int]:
    if name in {"resnet18", "resnet50"}:
        return _build_resnet(name=name, in_channels=in_channels)

    if name != "custom":
        raise ValueError("backbone name must be 'resnet18', 'resnet50', or 'custom'")

    if not custom_target:
        raise ValueError("custom backbone requires model.backbone.custom_target")

    constructor = _import_target(custom_target)
    kwargs = custom_kwargs or {}
    built = constructor(**kwargs)

    if isinstance(built, tuple):
        if len(built) != 2:
            raise ValueError("custom backbone tuple must be (encoder, feature_dim)")
        encoder, feature_dim = built
    else:
        encoder = built
        feature_dim = _infer_feature_dim(encoder)

    if not isinstance(encoder, nn.Module):
        raise ValueError("custom backbone constructor must return a torch.nn.Module")

    _replace_first_conv_if_needed(encoder, in_channels)
    _strip_classification_head(encoder)

    return encoder, int(feature_dim)


class ProjectionHead(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        hidden_dim = hidden_dim or input_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimCLRModel(nn.Module):
    def __init__(
        self,
        base_encoder: nn.Module,
        encoder_feature_dim: int,
        representation_dim: int,
        projection_dim: int,
        input_mode: str,
        universal_num_channels: int = 4,
    ):
        super().__init__()
        self.encoder = base_encoder
        self.input_mode = input_mode
        self.universal_num_channels = universal_num_channels

        self.representation_layer = nn.Linear(encoder_feature_dim, representation_dim)

        if self.input_mode == INPUT_MODE_UNIVERSAL:
            projection_input_dim = representation_dim * universal_num_channels
        else:
            projection_input_dim = representation_dim

        self.projection = ProjectionHead(
            input_dim=projection_input_dim,
            output_dim=projection_dim,
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_mode == INPUT_MODE_UNIVERSAL:
            batch_size, channels, height, width = x.shape
            if channels != self.universal_num_channels:
                raise ValueError(
                    f"Universal input mode expects {self.universal_num_channels} channels, got {channels}"
                )

            x = x.reshape(batch_size * channels, 1, height, width)
            features = self.encoder(x)
            representations = self.representation_layer(features)
            representations = representations.reshape(batch_size, channels, -1)
            return representations.reshape(batch_size, -1)

        features = self.encoder(x)
        return self.representation_layer(features)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.encode(x)
        z = self.projection(h)
        return {"h": h, "z": z}


def build_simclr_model(
    backbone_name: str,
    in_channels: int,
    input_mode: str,
    representation_dim: int,
    projection_dim: int,
    custom_target: Optional[str] = None,
    custom_kwargs: Optional[Dict[str, Any]] = None,
) -> SimCLRModel:
    encoder_in_channels = 1 if input_mode == INPUT_MODE_UNIVERSAL else in_channels

    encoder, feature_dim = build_backbone(
        name=backbone_name,
        in_channels=encoder_in_channels,
        custom_target=custom_target,
        custom_kwargs=custom_kwargs,
    )

    return SimCLRModel(
        base_encoder=encoder,
        encoder_feature_dim=feature_dim,
        representation_dim=representation_dim,
        projection_dim=projection_dim,
        input_mode=input_mode,
    )
