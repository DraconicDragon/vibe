from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np

from vibe.backends.base import (
    ArtifactMap,
    ArtifactSpec,
    Backend,
    ExecutionPlan,
    FileRole,
    ModelIdentity,
    ModelPlugin,
    ModelVariant,
    RuntimeExecutor,
)
from vibe.backends.runtime.pytorch import PyTorchBackend
from vibe.contracts import CalibrationProvider, LabelCatalogProvider
from vibe.metadata import CalibrationTable, LabelCatalog, LabelInfo, ModelNote, ModelSpecs, NoteLevel
from vibe.model_profiles import ScoreSemantics, build_scorer_profile
from vibe.plugins.shared.scores_utils import normalize_scalar
from vibe.results import ScoreResult
from vibe.settings import InferenceRequest
from vibe.tag_categories import TagCategory

logger = logging.getLogger(__name__)


# region Runtime Model Definition


_WAIFU_SCORER_RUNTIME_CLS: type | None = None
_WAIFU_SCORER_MOAS_CLASSES: tuple[type, type] | None = None


def _extract_clip_features(clip_model: Any, images: Any) -> Any:
    """Extract CLIP image features across transformers v4.x and v5.x return types."""
    features = clip_model.get_image_features(images)
    # todo: check if this works with transformers v4.x and v5.x
    if hasattr(features, "pooler_output"):
        features = features.pooler_output
    elif hasattr(features, "image_embeds"):
        features = features.image_embeds
    return features


def _get_runtime_model_cls(nn_module: Any) -> type:
    """Dynamically define the combined CLIP + MLP scorer module."""
    global _WAIFU_SCORER_RUNTIME_CLS
    if _WAIFU_SCORER_RUNTIME_CLS is not None:
        return _WAIFU_SCORER_RUNTIME_CLS

    class WaifuScorerRuntimeModel(nn_module.Module):
        """Combined CLIP image encoder + MLP scorer."""

        def __init__(self, *, clip_model: Any, mlp: Any) -> None:
            super().__init__()
            self.clip_model = clip_model
            self.mlp = mlp

        def forward(self, images: Any) -> Any:
            features = _extract_clip_features(self.clip_model, images)
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            return self.mlp(features).clamp(0, 10)

    _WAIFU_SCORER_RUNTIME_CLS = WaifuScorerRuntimeModel
    return _WAIFU_SCORER_RUNTIME_CLS


def _get_moas_runtime_classes(nn_module: Any, torch_module: Any) -> tuple[type, type]:
    """Dynamically define the MOAS ordinal head and combined 5-view CLIP runtime module."""
    global _WAIFU_SCORER_MOAS_CLASSES
    if _WAIFU_SCORER_MOAS_CLASSES is not None:
        return _WAIFU_SCORER_MOAS_CLASSES

    functional = nn_module.functional

    class MoasAestheticHead(nn_module.Module):
        """Small ordinal concat/LayerNorm aesthetic head for waifu-scorer-moas."""

        def __init__(self, config: dict[str, Any]) -> None:
            super().__init__()
            head = config["head"]
            if (head["kind"], head["objective"], head["fusion"], head["normalization"]) != (
                "small",
                "ordinal",
                "concat",
                "layer",
            ):
                raise ValueError("WaifuScorerMoas requires the small ordinal concat/LayerNorm head.")

            self.body = nn_module.Sequential(
                nn_module.Linear(config["dimension"] * config["views"], 512),
                nn_module.GELU(),
                nn_module.LayerNorm(512),
                nn_module.Dropout(head["dropout"]),
                nn_module.Linear(512, 128),
                nn_module.GELU(),
                nn_module.Dropout(head["dropout"]),
            )
            self.score_layer = nn_module.Linear(128, 1)
            self.attribute_layer = nn_module.Linear(128, 4)
            self.threshold_base = nn_module.Parameter(torch_module.tensor(-2.5))
            self.threshold_steps = nn_module.Parameter(torch_module.full((5,), 0.54))
            self.register_buffer("score_values", torch_module.tensor(config["label_scale"], dtype=torch_module.float32))

        def forward(self, features: Any) -> Any:
            target_dtype = self.score_layer.weight.dtype
            hidden = self.body(features.to(dtype=target_dtype).flatten(1))
            logits = self.score_layer(hidden).float()
            steps = self.threshold_steps.float()
            thresholds = self.threshold_base.float() + torch_module.cat(
                [steps.new_zeros(1), functional.softplus(steps).cumsum(0)]
            )
            cumulative = (logits - thresholds).sigmoid()
            probabilities = torch_module.cat(
                [1 - cumulative[:, :1], cumulative[:, :-1] - cumulative[:, 1:], cumulative[:, -1:]],
                dim=-1,
            )
            return (probabilities @ self.score_values.float()).unsqueeze(-1)

    class WaifuScorerMoasRuntimeModel(nn_module.Module):
        """Combined CLIP image encoder + 5-view ordinal MOAS head."""

        def __init__(self, *, clip_model: Any, head: Any, views: int, dimension: int) -> None:
            super().__init__()
            self.clip_model = clip_model
            self.head = head
            self.views = views
            self.dimension = dimension

        def forward(self, images: Any) -> Any:
            if images.ndim == 4:
                images = images.unsqueeze(0)
            batch_size, views, channels, height, width = images.shape
            if views != self.views:
                raise ValueError(f"Expected {self.views} image views, got {views}.")

            flat_images = images.reshape(batch_size * views, channels, height, width)
            features = _extract_clip_features(self.clip_model, flat_images).float()
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            return self.head(features.reshape(batch_size, views, self.dimension))

    _WAIFU_SCORER_MOAS_CLASSES = (MoasAestheticHead, WaifuScorerMoasRuntimeModel)
    return _WAIFU_SCORER_MOAS_CLASSES


# endregion


# region Plugin Base


class WaifuScorerBasePlugin(ModelPlugin):
    """Shared implementation for the Eugeoter waifu scorer models."""

    family_name = "Eugeoter Aesthetic Scorers"

    SCORE_MIN = 0.0
    SCORE_MAX = 10.0
    INPUT_SIZE = 768

    # Explicitly declare that WaifuScorer outputs an uncalibrated 0-10 regression score
    profile = build_scorer_profile(score_semantics=ScoreSemantics.UNCALIBRATED)
    implements = (LabelCatalogProvider,)
    notes = (
        ModelNote(
            title="Local folder filename collision",
            message=(
                "Both the scorer head and the CLIP backbone ('openai/clip-vit-large-patch14') "
                "use the filename 'model.safetensors'. When loading from a single local directory, "
                "rename one file and map it with file_name_map or source_map."
            ),
            level=NoteLevel.CAVEAT,
        ),
    )

    # NOTE: if user overrides source with local dir for example, then user needs to
    # use filename_map (or source_map) to allow for the same-filename files to load
    # (rename one weight file and use filename_map to point to it)
    variants = (
        ModelVariant(
            backend=Backend.PYTORCH,
            artifacts=(
                ArtifactSpec(
                    id="mlp_weights",
                    name="model.safetensors",
                    role=FileRole.WEIGHTS,
                ),
                ArtifactSpec(
                    id="clip_weights",
                    name="model.safetensors",
                    role=FileRole.WEIGHTS,
                    repo_id="openai/clip-vit-large-patch14",
                ),
                ArtifactSpec(
                    id="clip_config",
                    name="config.json",
                    role=FileRole.CONFIG,
                    repo_id="openai/clip-vit-large-patch14",
                ),
                ArtifactSpec(
                    id="clip_preprocessor",
                    name="preprocessor_config.json",
                    role=FileRole.CONFIG,
                    repo_id="openai/clip-vit-large-patch14",
                ),
            ),
        ),
    )

    catalog: LabelCatalog
    _clip_preprocess: Any | None = None

    def load_ancillary(self, artifacts: ArtifactMap) -> None:
        """Initialize the CLIP preprocessor from its exact resolved artifact path."""
        preprocessor_path = artifacts.get("clip_preprocessor")

        try:
            from transformers import CLIPImageProcessor
        except ImportError as exc:
            raise RuntimeError("transformers is required for WaifuScorer.") from exc

        try:
            with preprocessor_path.open("r", encoding="utf-8") as f:
                prep_dict = json.load(f)
            self._clip_preprocess = CLIPImageProcessor.from_dict(prep_dict)
        except Exception as exc:
            raise RuntimeError(f"Failed to load CLIP preprocessor from '{preprocessor_path}': {exc}") from exc

        self.catalog = LabelCatalog(
            labels=(LabelInfo(index=0, name="score", category=TagCategory.GENERAL),),
            categories=(TagCategory.GENERAL,),
        )

    def _load_clip_model(self, artifacts: ArtifactMap) -> Any:
        """Instantiate CLIPModel from clip_config and load clip_weights on CPU."""
        try:
            from safetensors.torch import load_file
            from transformers import CLIPConfig, CLIPModel
        except ImportError as exc:
            raise RuntimeError("PyTorch, safetensors, and transformers are required.") from exc

        # Load CLIP Config from exact artifact path
        config_path = artifacts.get("clip_config")
        try:
            with config_path.open("r", encoding="utf-8") as f:
                config_dict = json.load(f)
            clip_config = CLIPConfig.from_dict(config_dict)
        except Exception as exc:
            raise RuntimeError(f"Failed to load CLIP config from '{config_path}': {exc}") from exc

        # Instantiate CLIPModel from config and load exact weights file
        clip_model = CLIPModel(clip_config)
        clip_weights_path = artifacts.get("clip_weights")
        try:
            if clip_weights_path.suffix.lower() == ".safetensors":
                clip_state = load_file(clip_weights_path, device="cpu")
            else:
                import torch

                clip_state = torch.load(clip_weights_path, map_location="cpu")
            clip_model.load_state_dict(clip_state, strict=False, assign=True)
        except Exception as exc:
            raise RuntimeError(f"Failed to load CLIP weights from '{clip_weights_path}': {exc}") from exc

        clip_model.eval()
        clip_model.requires_grad_(False)
        return clip_model

    def build_runtime(self, artifacts: ArtifactMap, plan: ExecutionPlan) -> RuntimeExecutor:
        """Construct the combined PyTorch model graph using exact artifact paths."""
        if plan.backend != Backend.PYTORCH:
            raise ValueError(f"WaifuScorer only supports PyTorch backend, got '{plan.backend}'.")

        try:
            from safetensors.torch import load_file
            from torch import nn
        except ImportError as exc:
            raise RuntimeError("PyTorch, safetensors, and transformers are required.") from exc

        clip_model = self._load_clip_model(artifacts)

        # Build and load MLP Head
        mlp = self._build_mlp(nn)
        mlp_path = artifacts.get("mlp_weights")
        try:
            mlp_state = load_file(mlp_path, device="cpu")
            normalized_state = self._normalize_mlp_state_dict(mlp_state)
            mlp.load_state_dict(normalized_state, strict=True, assign=True)
            mlp.eval()
        except Exception as exc:
            raise RuntimeError(f"Failed to load MLP weights from '{mlp_path}': {exc}") from exc

        # Assemble Combined Runtime Model
        runtime_cls = _get_runtime_model_cls(nn)
        model = runtime_cls(clip_model=clip_model, mlp=mlp)

        backend = PyTorchBackend()
        backend.load(model, plan)
        return backend

    def preprocess(self, image: Any, request: InferenceRequest | None = None) -> Any:
        if self._clip_preprocess is None:
            raise RuntimeError("Waifu scorer preprocessor is not loaded.")

        try:
            batch = self._clip_preprocess(image, return_tensors="pt")
            return batch["pixel_values"]
        except Exception as exc:
            raise RuntimeError(f"Waifu scorer preprocess failed: {exc}") from exc

    def postprocess(self, raw_output: Any) -> ScoreResult:
        scores = np.asarray(raw_output, dtype=np.float32).reshape(-1)
        score = 0.0 if scores.size == 0 else float(np.clip(scores[0], self.SCORE_MIN, self.SCORE_MAX))

        return ScoreResult(
            score=score,
            score_min=self.SCORE_MIN,
            score_max=self.SCORE_MAX,
            normalized_score=normalize_scalar(score, self.SCORE_MIN, self.SCORE_MAX),
        )

    def _normalize_mlp_state_dict(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        if not state_dict:
            return state_dict

        # Strip non-parameter batchnorm tracking counters
        clean = {k: v for k, v in state_dict.items() if not k.endswith(".num_batches_tracked")}

        # Prefixes added by PyTorch Lightning, torch.compile, or nested module wrappers
        prefixes = ("_orig_mod.", "model.", "mlp.", "layers.")

        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if any(k.startswith(prefix) for k in clean):
                    clean = {(k.removeprefix(prefix)): v for k, v in clean.items()}
                    changed = True

        return clean

    def _build_mlp(self, nn: Any) -> Any:
        return nn.Sequential(
            nn.Linear(self.INPUT_SIZE, 2048),
            nn.ReLU(),
            nn.BatchNorm1d(2048),
            nn.Dropout(0.3),
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.1),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )


# endregion


# region Concrete Plugins


class WaifuScorerV3Plugin(WaifuScorerBasePlugin):
    identity = ModelIdentity(
        model_id="waifu-scorer-v3",
        display_name="Waifu Scorer v3",
        description="Anime image aesthetic scorer using CLIP ViT-L/14 image encoder and Waifu Scorer v3 MLP head.",
    )
    specs = ModelSpecs(param_count=430_414_786, release_date="2024-09-05")
    default_repo_id = "Eugeoter/waifu-scorer-v3"


class WaifuScorerV4Plugin(WaifuScorerBasePlugin):
    identity = ModelIdentity(
        model_id="waifu-scorer-v4-beta",
        display_name="Waifu Scorer v4 Beta",
        description="Anime image aesthetic scorer using CLIP ViT-L/14 image encoder and Waifu Scorer v4-beta MLP head.",
    )
    specs = ModelSpecs(param_count=430_414_786, release_date="2024-10-09")
    default_repo_id = "Eugeoter/waifu-scorer-v4-beta"


class WaifuScorerMoasPlugin(WaifuScorerBasePlugin):
    identity = ModelIdentity(
        model_id="waifu-scorer-moas",
        display_name="Waifu Scorer Moas",
        description="Anime image aesthetic scorer using CLIP ViT-L/14 5-view features and an ordinal LayerNorm head.",
    )
    SCORE_MIN = 0.0
    SCORE_MAX = 1.0

    profile = build_scorer_profile(
        score_semantics=ScoreSemantics.UNCALIBRATED,
        output_extras={"raw_score": "Uncalibrated ordinal score before isotonic calibration."},
    )
    implements = (LabelCatalogProvider, CalibrationProvider)
    notes = (
        ModelNote(
            title="Local folder filename collision",
            message=(
                "Both the scorer head and the CLIP backbone ('openai/clip-vit-large-patch14') "
                "use 'model.safetensors' and 'config.json'. When loading from a single local directory, "
                "rename the colliding files and map them with file_name_map or source_map."
            ),
            level=NoteLevel.CAVEAT,
        ),
    )
    specs = ModelSpecs(param_count=None, release_date="2026-11-03")  # todo fill in param count
    default_repo_id = "Eugeoter/waifu-scorer-moas"
    variants = (
        ModelVariant(
            backend=Backend.PYTORCH,
            artifacts=(
                ArtifactSpec(
                    id="mlp_weights",
                    name="model.safetensors",
                    role=FileRole.WEIGHTS,
                ),
                ArtifactSpec(
                    id="moas_config",
                    name="config.json",
                    role=FileRole.CONFIG,
                ),
                ArtifactSpec(
                    id="clip_weights",
                    name="model.safetensors",
                    role=FileRole.WEIGHTS,
                    repo_id="openai/clip-vit-large-patch14",
                ),
                ArtifactSpec(
                    id="clip_config",
                    name="config.json",
                    role=FileRole.CONFIG,
                    repo_id="openai/clip-vit-large-patch14",
                ),
                ArtifactSpec(
                    id="clip_preprocessor",
                    name="preprocessor_config.json",
                    role=FileRole.CONFIG,
                    repo_id="openai/clip-vit-large-patch14",
                ),
            ),
        ),
    )

    calibration: CalibrationTable
    _moas_config: dict[str, Any] | None = None

    def load_ancillary(self, artifacts: ArtifactMap) -> None:
        super().load_ancillary(artifacts)

        config_path = artifacts.get("moas_config")
        try:
            with config_path.open("r", encoding="utf-8") as f:
                moas_cfg = json.load(f)
        except Exception as exc:
            raise RuntimeError(f"Failed to load MOAS config from '{config_path}': {exc}") from exc

        if not isinstance(moas_cfg, dict) or "head" not in moas_cfg or "label_scale" not in moas_cfg:
            raise RuntimeError(f"Invalid MOAS config.json in '{config_path}'.")

        views = int(moas_cfg.get("views", 5))
        if views != 5:
            raise RuntimeError(f"WaifuScorerMoasPlugin expects 5 views, got {views}.")

        self._moas_config = moas_cfg

        cal = moas_cfg.get("calibration")
        if isinstance(cal, dict) and cal.get("x") and cal.get("y"):
            self.calibration = CalibrationTable(
                x=np.asarray(cal["x"], dtype=np.float64),
                y=np.asarray(cal["y"], dtype=np.float64),
                source="config.json",
            )
        else:
            self.calibration = CalibrationTable(
                x=np.asarray([0.0, 1.0], dtype=np.float64),
                y=np.asarray([0.0, 1.0], dtype=np.float64),
                source="identity",
            )

    def build_runtime(self, artifacts: ArtifactMap, plan: ExecutionPlan) -> RuntimeExecutor:
        if plan.backend != Backend.PYTORCH:
            raise ValueError(f"WaifuScorer only supports PyTorch backend, got '{plan.backend}'.")
        if self._moas_config is None:
            raise RuntimeError("MOAS config must be loaded via load_ancillary() before build_runtime().")

        try:
            import torch
            from safetensors.torch import load_file
            from torch import nn
        except ImportError as exc:
            raise RuntimeError("PyTorch, safetensors, and transformers are required.") from exc

        clip_model = self._load_clip_model(artifacts)
        head_cls, runtime_cls = _get_moas_runtime_classes(nn, torch)

        head = head_cls(self._moas_config)
        head_path = artifacts.get("mlp_weights")
        try:
            head_state = load_file(head_path, device="cpu")
            head.load_state_dict(head_state, strict=True, assign=True)
            head.eval()
            head.requires_grad_(False)
        except Exception as exc:
            raise RuntimeError(f"Failed to load MOAS head weights from '{head_path}': {exc}") from exc

        model = runtime_cls(
            clip_model=clip_model,
            head=head,
            views=int(self._moas_config["views"]),
            dimension=int(self._moas_config["dimension"]),
        )

        backend = PyTorchBackend()
        backend.load(model, plan)
        return backend

    def _build_moas_views(self, image: Any) -> list[Any]:
        from PIL import Image, ImageOps

        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image))

        image = ImageOps.exif_transpose(image).convert("RGB")
        side = max(image.size)
        full = Image.new("RGB", (side, side), (127, 127, 127))
        full.paste(image, ((side - image.width) // 2, (side - image.height) // 2))

        width, height = image.size
        if min(width, height) < 2:
            return [full] + [image] * 4

        return [full] + [
            image.crop((x * width // 2, y * height // 2, (x + 1) * width // 2, (y + 1) * height // 2))
            for y in range(2)
            for x in range(2)
        ]

    def preprocess(self, image: Any, request: InferenceRequest | None = None) -> Any:
        if self._clip_preprocess is None:
            raise RuntimeError("Waifu scorer preprocessor is not loaded.")

        try:
            views = self._build_moas_views(image)
            batch = self._clip_preprocess(views, return_tensors="pt")
            # Shape (1, 5, 3, H, W) so default collate_batch stacks batches along dim=0
            return batch["pixel_values"].unsqueeze(0)
        except Exception as exc:
            raise RuntimeError(f"Waifu scorer MOAS preprocess failed: {exc}") from exc

    def postprocess(self, raw_output: Any) -> ScoreResult:
        scores = np.asarray(raw_output, dtype=np.float32).reshape(-1)
        raw_score = 0.0 if scores.size == 0 else float(np.clip(scores[0], self.SCORE_MIN, self.SCORE_MAX))

        cal_score = (
            float(np.interp(raw_score, self.calibration.x, self.calibration.y))
            if getattr(self, "calibration", None) is not None
            else raw_score
        )
        cal_score = float(np.clip(cal_score, self.SCORE_MIN, self.SCORE_MAX))

        return ScoreResult(
            score=cal_score,
            score_min=self.SCORE_MIN,
            score_max=self.SCORE_MAX,
            normalized_score=normalize_scalar(cal_score, self.SCORE_MIN, self.SCORE_MAX),
            extras={"raw_score": raw_score},
        )


# endregion
