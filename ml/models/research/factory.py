"""Central factory for MARINeX research model variants (M1–M12 presets)."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Union

from ml.models.research.config import ResearchModuleConfig
from ml.models.research.modular_unet import ModularResearchUNet
from ml.models.unet import UNetBaseline

# Proposed experiment IDs — checked against stage_c_plus matrices; new runs only.
RESEARCH_VARIANTS: Dict[str, Dict[str, Any]] = {
    "B0": {},
    "M1": {"contrastive": {"enabled": True}},
    "M2": {"scene": {"enabled": True, "pooling": "mean"}},
    "M3": {"attention": {"channel": True}},
    "M4": {"multi_scale_context": True},
    "M5": {"boundary": {"enabled": True}},
    "M6": {"texture": {"enabled": True, "extra_in_channels": 2}},
    "M7": {"attention": {"combined_scag": True}, "multi_scale_context": True},
    "M8": {"scene": {"enabled": True}, "contrastive": {"enabled": True}},
    "M9": {"candidate": {"enabled": True, "supervision_mode": "mask_boxes"}},
    "M10": {
        "scene": {"enabled": True},
        "contrastive": {"enabled": True},
        "boundary": {"enabled": True},
        "attention": {"combined_scag": True},
    },
    "M11": {"foundation_adapter": True},
    "M12": {"scene": {"enabled": True}, "attention": {"channel": True}},
}


def _merge_variant(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out


def build_research_model(
    variant: str = "B0",
    in_channels: int = 2,
    num_classes: int = 1,
    base_features: int = 32,
    modules: Union[Dict[str, Any], None] = None,
    **kwargs: Any,
) -> Any:
    """
    Build B0 baseline or modular research U-Net.

    B0 with no optional modules returns ``UNetBaseline`` for checkpoint parity with
    ``real_s1_train``.
    """
    variant = variant.upper()
    if variant not in RESEARCH_VARIANTS:
        raise ValueError(
            "Unknown research variant %r. Known IDs: %s"
            % (variant, ", ".join(sorted(RESEARCH_VARIANTS)))
        )
    preset = deepcopy(RESEARCH_VARIANTS[variant])
    if modules:
        preset = _merge_variant(preset, modules)
    preset.setdefault("variant_id", variant)
    preset.setdefault("in_channels", in_channels)
    preset.setdefault("num_seg_classes", num_classes)
    preset.setdefault("base_features", base_features)
    for k, v in kwargs.items():
        if v is not None:
            preset[k] = v

    cfg = ResearchModuleConfig.from_dict(preset)
    if not cfg.uses_research_wrapper():
        return UNetBaseline(in_channels=in_channels, num_classes=num_classes, base_features=base_features)
    return ModularResearchUNet(cfg)


def build_research_model_from_yaml(model_section: Dict[str, Any]) -> Any:
    variant = str(model_section.get("variant_id", model_section.get("research_variant", "B0")))
    return build_research_model(
        variant=variant,
        in_channels=int(model_section.get("in_channels", 2)),
        num_classes=int(model_section.get("num_classes", 1)),
        base_features=int(model_section.get("base_features", 32)),
        modules=model_section.get("modules"),
    )