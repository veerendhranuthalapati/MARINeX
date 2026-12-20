"""Research model module configuration (all optional modules default off)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class AttentionConfig:
    channel: bool = False
    spatial: bool = False
    combined_scag: bool = False
    multi_level_stages: List[str] = field(default_factory=list)  # e.g. enc3, enc4, bottleneck
    global_context: str = ""  # "", "gap", "ppm", "dilated"


@dataclass
class ContrastiveConfig:
    enabled: bool = False
    projection_dim: int = 128
    hidden_dim: int = 256
    feature_source: str = "bottleneck"  # bottleneck | encoder_stage
    temperature: float = 0.07
    use_queue: bool = False
    queue_size: int = 4096


@dataclass
class SceneHeadConfig:
    enabled: bool = False
    num_classes: int = 3
    pooling: str = "mean"  # mean | max | attention
    dropout: float = 0.1


@dataclass
class BoundaryHeadConfig:
    enabled: bool = False


@dataclass
class CandidateHeadConfig:
    enabled: bool = False
    num_classes: int = 4
    supervision_mode: str = "none"  # none | mask_boxes | scene_mil | human_review


@dataclass
class TextureFusionConfig:
    enabled: bool = False
    extra_in_channels: int = 0


@dataclass
class EnvFusionConfig:
    enabled: bool = False
    env_dim: int = 0


@dataclass
class ResearchModuleConfig:
    variant_id: str = "B0"
    in_channels: int = 2
    num_seg_classes: int = 1
    base_features: int = 32
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    contrastive: ContrastiveConfig = field(default_factory=ContrastiveConfig)
    scene: SceneHeadConfig = field(default_factory=SceneHeadConfig)
    boundary: BoundaryHeadConfig = field(default_factory=BoundaryHeadConfig)
    candidate: CandidateHeadConfig = field(default_factory=CandidateHeadConfig)
    texture: TextureFusionConfig = field(default_factory=TextureFusionConfig)
    env: EnvFusionConfig = field(default_factory=EnvFusionConfig)
    multi_scale_context: bool = False
    foundation_adapter: bool = False

    @classmethod
    def from_dict(cls, raw: Optional[Dict[str, Any]]) -> "ResearchModuleConfig":
        if not raw:
            return cls()
        att = raw.get("attention") or {}
        con = raw.get("contrastive") or {}
        scn = raw.get("scene") or {}
        bnd = raw.get("boundary") or {}
        cand = raw.get("candidate") or {}
        tex = raw.get("texture") or {}
        env = raw.get("env") or {}
        return cls(
            variant_id=str(raw.get("variant_id", raw.get("id", "B0"))),
            in_channels=int(raw.get("in_channels", 2)),
            num_seg_classes=int(raw.get("num_seg_classes", raw.get("num_classes", 1))),
            base_features=int(raw.get("base_features", 32)),
            attention=AttentionConfig(
                channel=bool(att.get("channel", False)),
                spatial=bool(att.get("spatial", False)),
                combined_scag=bool(att.get("combined_scag", False)),
                multi_level_stages=list(att.get("multi_level_stages") or []),
                global_context=str(att.get("global_context") or ""),
            ),
            contrastive=ContrastiveConfig(
                enabled=bool(con.get("enabled", False)),
                projection_dim=int(con.get("projection_dim", 128)),
                hidden_dim=int(con.get("hidden_dim", 256)),
                feature_source=str(con.get("feature_source", "bottleneck")),
                temperature=float(con.get("temperature", 0.07)),
                use_queue=bool(con.get("use_queue", False)),
                queue_size=int(con.get("queue_size", 4096)),
            ),
            scene=SceneHeadConfig(
                enabled=bool(scn.get("enabled", False)),
                num_classes=int(scn.get("num_classes", 3)),
                pooling=str(scn.get("pooling", "mean")),
                dropout=float(scn.get("dropout", 0.1)),
            ),
            boundary=BoundaryHeadConfig(enabled=bool(bnd.get("enabled", False))),
            candidate=CandidateHeadConfig(
                enabled=bool(cand.get("enabled", False)),
                num_classes=int(cand.get("num_classes", 4)),
                supervision_mode=str(cand.get("supervision_mode", "none")),
            ),
            texture=TextureFusionConfig(
                enabled=bool(tex.get("enabled", False)),
                extra_in_channels=int(tex.get("extra_in_channels", 0)),
            ),
            env=EnvFusionConfig(
                enabled=bool(env.get("enabled", False)),
                env_dim=int(env.get("env_dim", 0)),
            ),
            multi_scale_context=bool(raw.get("multi_scale_context", False)),
            foundation_adapter=bool(raw.get("foundation_adapter", False)),
        )

    def uses_research_wrapper(self) -> bool:
        if self.foundation_adapter:
            return True
        if self.multi_scale_context:
            return True
        if self.texture.enabled and self.texture.extra_in_channels > 0:
            return True
        if self.env.enabled:
            return True
        if self.boundary.enabled:
            return True
        if self.candidate.enabled:
            return True
        if self.scene.enabled:
            return True
        if self.contrastive.enabled:
            return True
        att = self.attention
        if att.channel or att.spatial or att.combined_scag or att.multi_level_stages or att.global_context:
            return True
        return False