"""Opt-in S1 + VH/VV soft-gate detector adapter.

Reuses ``ml/cascade/`` for preprocessing, model loading, 2048x2048 tiled S1
reconstruction, classifier input preparation, and soft gating. Does not
reimplement cascade preprocessing or gating logic.

CPU-only by default. Inputs without a real CRS emit ``georeferenced=False``,
``crs=None``, and ``polygons=[]`` so nothing is drawn on the map.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from app.core.config import settings
from app.services.detection.base import BaseOilSpillDetector


def _repo_root() -> Path:
    probe = Path(__file__).resolve().parents[4]
    for _ in range(6):
        if (probe / "ml" / "cascade" / "infer.py").is_file():
            return probe
        probe = probe.parent
    return settings.BASE_DIR.parent


def _ensure_ml_path() -> Path:
    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class S1SoftGateDetector(BaseOilSpillDetector):
    """Opt-in adapter wrapping ``ml/cascade/`` (frozen S1 + VH/VV soft gate)."""

    METHOD_NAME = "S1_SOFT_GATE"
    EXPECTED_SHAPE = (2048, 2048, 2)
    DEFAULT_THRESHOLD = 0.50
    CLASSIFIER_REL_PATH = (
        "experiments/runs_new/cascade_2026-12-26/classifier_vh_vv/checkpoint_best.pt"
    )

    def __init__(
        self,
        threshold: Optional[float] = None,
        classifier_path: Optional[Path] = None,
        device: str = "cpu",
        batch_size: int = 8,
    ):
        self.threshold = (
            float(self.DEFAULT_THRESHOLD) if threshold is None else float(threshold)
        )
        self.device = device
        self.batch_size = int(batch_size)
        self._root = _ensure_ml_path()
        self._classifier_path = (
            Path(classifier_path)
            if classifier_path is not None
            else self._root / self.CLASSIFIER_REL_PATH
        )
        self._s1_model = None
        self._clf_model = None
        self._refs: Optional[Tuple[float, float]] = None
        self._hashes: Dict[str, str] = {}
        self._is_loaded = False

    def load_model(self) -> None:
        if self._is_loaded:
            return
        import torch
        from ml.cascade.classifier import build_classifier
        from ml.cascade.infer import S1_CKPT, S1_REF, load_s1, load_s1_refs

        for label, path in (
            ("s1_checkpoint", S1_CKPT),
            ("s1_scene_norm_ref", S1_REF),
            ("classifier_checkpoint", self._classifier_path),
        ):
            if not path.is_file():
                raise FileNotFoundError(
                    f"S1_SOFT_GATE required artifact '{label}' not found at '{path}'."
                )

        self._s1_model = load_s1(self.device)
        self._refs = load_s1_refs()

        clf = build_classifier("vh_vv")
        ck = torch.load(self._classifier_path, map_location="cpu", weights_only=False)
        state = ck.get("model_state_dict", ck)
        clf.load_state_dict(state)
        self._clf_model = clf.to(self.device).eval()

        self._hashes = {
            "s1_checkpoint_sha256": _sha256_file(S1_CKPT),
            "s1_scene_norm_ref_sha256": _sha256_file(S1_REF),
            "classifier_checkpoint_sha256": _sha256_file(self._classifier_path),
        }
        self._is_loaded = True

    def _load_input_array(self, image_input: Any) -> np.ndarray:
        if image_input is None:
            raise ValueError(
                "S1_SOFT_GATE requires a 2-band float32 dB [VH, VV] array or .npz path; got None."
            )
        if isinstance(image_input, (str, os.PathLike)):
            path = Path(image_input)
            if not path.is_file():
                raise FileNotFoundError(
                    f"S1_SOFT_GATE input file not found: '{path}'."
                )
            if path.suffix.lower() != ".npz":
                raise ValueError(
                    f"S1_SOFT_GATE expects a .npz cache containing 2-band float32 dB [VH, VV] "
                    f"image data (got '{path.suffix}')."
                )
            with zipfile.ZipFile(path) as zf:
                member = "img.npy" if "img.npy" in zf.namelist() else None
                if member is None:
                    raise ValueError(
                        f"S1_SOFT_GATE .npz '{path.name}' is missing required member 'img.npy'."
                    )
                with np.load(path, allow_pickle=False) as blob:
                    arr = np.asarray(blob["img"], dtype=np.float32)
            return arr
        if isinstance(image_input, np.ndarray):
            return image_input.astype(np.float32, copy=False)
        raise ValueError(
            f"S1_SOFT_GATE unsupported input type {type(image_input).__name__}; "
            "expected numpy.ndarray of shape (2048, 2048, 2) or .npz file path."
        )

    def _validate_vh_vv(
        self, arr: np.ndarray, channel_order: str = "vh_vv"
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if channel_order.lower() != "vh_vv":
            raise ValueError(
                f"S1_SOFT_GATE requires channel_order='vh_vv' ([VH, VV] dB); got {channel_order!r}."
            )
        if arr.ndim != 3 or arr.shape != self.EXPECTED_SHAPE:
            raise ValueError(
                f"S1_SOFT_GATE expects shape {self.EXPECTED_SHAPE} float32 dB [VH, VV]; "
                f"got shape {arr.shape} dtype={arr.dtype}."
            )
        if not np.isfinite(arr).all():
            raise ValueError(
                "S1_SOFT_GATE input contains NaN or Inf values."
            )

        from ml.data.real.scene_norm import valid_mask

        valid = valid_mask(arr)
        if not valid.any():
            raise ValueError(
                "S1_SOFT_GATE input has no valid pixels (both VH and VV are zero everywhere)."
            )

        vh_med = float(np.median(arr[:, :, 0][valid]))
        vv_med = float(np.median(arr[:, :, 1][valid]))
        if vh_med > vv_med + 1.0:
            raise ValueError(
                f"S1_SOFT_GATE channel order check failed: expected [VH, VV] dB where VH < VV "
                f"over ocean, but got ch0 median={vh_med:.3f} dB > ch1 median={vv_med:.3f} dB "
                "(channels appear swapped)."
            )

        return arr, {
            "channel_order": "VH,VV",
            "ch0_median_db": vh_med,
            "ch1_median_db": vv_med,
            "valid_fraction": float(valid.mean()),
        }

    def _run_cascade(
        self,
        image_input: Any,
        *,
        threshold: Optional[float] = None,
        channel_order: str = "vh_vv",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        import torch
        from ml.cascade.classifier import prepare_classifier_input
        from ml.cascade.gates import soft_gate
        from ml.cascade.infer import prepare_segmenter_image, reconstruct_map

        t0 = time.perf_counter()
        raw_arr = self._load_input_array(image_input)
        img, ch_meta = self._validate_vh_vv(raw_arr, channel_order=channel_order)
        # Match ml/cascade/data.py: normalize_raster clips to [-50, 10] float32.
        img_clipped = np.clip(img, -50.0, 10.0).astype(np.float32, copy=False)

        self.load_model()
        assert self._s1_model is not None and self._clf_model is not None and self._refs is not None

        prepared = prepare_segmenter_image(img_clipped, "s1", self._refs)
        s1_prob = reconstruct_map(
            self._s1_model, prepared, device=self.device, batch_size=self.batch_size
        )

        clf_x = prepare_classifier_input(img_clipped, "vh_vv").unsqueeze(0).to(self.device)
        with torch.inference_mode():
            scene_proba = self._clf_model(clf_x).softmax(dim=1)[0].cpu().numpy()

        gated = soft_gate(s1_prob, scene_proba)
        thr = self.threshold if threshold is None else float(threshold)
        binary = (gated >= np.float32(thr)).astype(np.uint8)
        elapsed_s = time.perf_counter() - t0

        oil_pixels = int(binary.sum())
        mean_prob = float(gated[binary == 1].mean()) if oil_pixels > 0 else 0.0
        meta: Dict[str, Any] = {
            "adapter": "S1SoftGateDetector",
            "method": self.METHOD_NAME,
            "device": self.device,
            "threshold": thr,
            "scene_proba": {
                "no_oil": float(scene_proba[0]),
                "oil": float(scene_proba[1]),
                "lookalike": float(scene_proba[2]),
            },
            "scene_proba_list": [float(x) for x in scene_proba],
            "oil_pixel_count_raw": oil_pixels,
            "coverage_ratio_raw": float(oil_pixels / max(binary.size, 1)),
            "mean_probability": mean_prob,
            "raw_probability_available": True,
            "cpu_seconds": float(elapsed_s),
            "refs": [float(self._refs[0]), float(self._refs[1])],
            **ch_meta,
            **self._hashes,
        }
        return binary, gated, scene_proba, meta

    def segment(self, image_input: Any, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        binary, _gated, _scene_proba, meta = self._run_cascade(
            image_input,
            threshold=kwargs.get("threshold"),
            channel_order=kwargs.get("channel_order", "vh_vv"),
        )
        return binary, meta

    def predict(self, image_input: Any, **kwargs) -> Dict[str, Any]:
        crs = kwargs.get("crs")
        georeferenced = bool(kwargs.get("georeferenced", False)) and bool(crs)
        binary, gated, _scene_proba, meta = self._run_cascade(
            image_input,
            threshold=kwargs.get("threshold"),
            channel_order=kwargs.get("channel_order", "vh_vv"),
        )
        oil_pixels = meta["oil_pixel_count_raw"]
        confidence = meta["mean_probability"] if oil_pixels > 0 else 0.0
        meta["georeferenced"] = georeferenced
        meta["crs"] = crs if georeferenced else None

        return {
            "model_name": self.METHOD_NAME,
            "model_id": self.METHOD_NAME,
            "oil_detected": bool(oil_pixels > 0),
            "oil_pixels_raw": oil_pixels,
            "oil_pixels_post": oil_pixels,
            "coverage_percentage": round(meta["coverage_ratio_raw"] * 100.0, 2),
            "confidence": round(confidence, 4),
            "threshold": meta["threshold"],
            "georeferenced": georeferenced,
            "crs": crs if georeferenced else None,
            "raw_mask": binary,
            "post_mask": binary,
            "probs": gated,
            "polygons": [] if not georeferenced else [],
            "scene_proba": meta["scene_proba"],
            "cpu_seconds": meta["cpu_seconds"],
            "meta": meta,
            "metadata": meta,
        }

    def confidence(self) -> float:
        return self.threshold

    def metadata(self) -> Dict[str, Any]:
        from ml.cascade.infer import S1_CKPT, S1_REF

        return {
            "adapter": "S1SoftGateDetector",
            "architecture": self.METHOD_NAME,
            "channels": "VH,VV (Sigma0 dB, shape 2048x2048x2)",
            "preprocessing": "ml.cascade (scene_norm for S1; raw clip [-50,10]->[0,1] area-256 for classifier)",
            "gating": "ml.cascade.gates.soft_gate (p_pixel * p_oil)",
            "calibrated_threshold": self.threshold,
            "status": "OPERATIONAL" if self._is_loaded else "OPT_IN_READY",
            "s1_checkpoint": str(S1_CKPT),
            "s1_scene_norm_ref": str(S1_REF),
            "classifier_checkpoint": str(self._classifier_path),
            "raw_output_preserved": True,
            "georeferenced_default": False,
            "disclaimer": (
                "Opt-in REAL_S1 research cascade. Outputs are not georeferenced unless "
                "real CRS metadata is provided. Not a replacement for the default detector."
            ),
            **self._hashes,
        }
