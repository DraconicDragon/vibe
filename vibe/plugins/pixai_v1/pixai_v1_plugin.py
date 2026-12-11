"""
PixAI Tagger v1.0 ModelPlugin implementation.
High-resolution (1008x1008) multi-label anime tagger based on SAM-3 ViTDet by PixAI Labs.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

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
from vibe.contracts import LabelCatalogProvider
from vibe.metadata import LabelCatalog, LabelInfo, ModelNote, ModelSpecs, NoteLevel, TagFilterRecommendation
from vibe.model_profiles import build_tagger_profile
from vibe.plugins.shared.tagger_shared import (
    build_categorized_tag_result,
    normalize_output_scores,
)
from vibe.results import TagResult
from vibe.settings import InferenceRequest
from vibe.tag_categories import TagCategory

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

_PIXAI_CATEGORIES = (
    TagCategory.GENERAL,
    TagCategory.CHARACTER,
    TagCategory.COPYRIGHT,
    TagCategory.STYLE,
    TagCategory.META,
    TagCategory.RATING,
)


def _preprocess_pixai_torch(image: Any, target_size: int = 1008) -> torch.Tensor:
    """
    Preprocess PIL Image or NumPy array into a normalized PyTorch tensor [1, 3, 1008, 1008].
    Exact match to PixAI's original torchvision float32 RescalePadProcessor.
    """
    import torchvision.transforms.functional as vF
    from torchvision import transforms

    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))

    if image.mode != "RGB":
        image = image.convert("RGBA")
        canvas = Image.new("RGBA", image.size, (255, 255, 255))
        canvas.alpha_composite(image)
        image = canvas.convert("RGB")

    tensor = vF.to_tensor(image)  # Float32 [0.0, 1.0], shape [C, H, W]

    # Aspect-preserving rescale and center pad in float32
    h, w = tensor.shape[-2:]
    if h != target_size or w != target_size:
        r = min(target_size / h, target_size / w)
        new_h, new_w = int(h * r), int(w * r)
        ph = target_size - new_h
        pw = target_size - new_w
        left = pw // 2
        right = pw - left
        top = ph // 2
        bottom = ph - top
        tensor = transforms.functional.resize(tensor, [new_h, new_w])
        tensor = transforms.functional.pad(tensor, [left, top, right, bottom], 0)

    normalized = vF.normalize(tensor, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    return normalized.unsqueeze(0)


def _preprocess_pixai_pillow(image: Any, target_size: int = 1008) -> np.ndarray:
    """
    Preprocess image using pure Pillow + NumPy for ONNX or non-PyTorch backends.
    Aspect-preserving rescale, center-pad with black (0), normalized to [-1.0, 1.0].
    """
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))

    if image.mode != "RGB":
        image = image.convert("RGBA")
        canvas = Image.new("RGBA", image.size, (255, 255, 255))
        canvas.alpha_composite(image)
        image = canvas.convert("RGB")

    w, h = image.size
    if h != target_size or w != target_size:
        r = min(target_size / h, target_size / w)
        new_w, new_h = int(w * r), int(h * r)
        image = image.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)

        padded = Image.new("RGB", (target_size, target_size), (0, 0, 0))
        left = (target_size - new_w) // 2
        top = (target_size - new_h) // 2
        padded.paste(image, (left, top))
        image = padded

    arr = (np.asarray(image, dtype=np.float32) / 127.5) - 1.0
    arr = np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))
    return np.expand_dims(arr, axis=0)


class PixAITaggerPlugin(ModelPlugin):
    """PixAI Tagger v1.0 ModelPlugin implementation."""

    family_name = "PixAI Taggers"

    identity = ModelIdentity(
        model_id="pixai-tagger-v1.0",
        display_name="PixAI Tagger v1.0",
        description="Anime image tagger by PixAI Labs based on SAM-3 ViTDet with 30k+ tags.",
    )
    specs = ModelSpecs(
        param_count=486_346_909,
        tag_count={
            TagCategory.RATING: 4,
            TagCategory.META: 145,
            TagCategory.STYLE: 4917,
            TagCategory.GENERAL: 15043,
            TagCategory.COPYRIGHT: 2460,
            TagCategory.CHARACTER: 8308,
        },
        cutoff_date="2026-05",
        release_date="2026-09-16",
    )
    default_repo_id = "pixai-labs/pixai-tagger-v1.0"

    profile = build_tagger_profile(
        categories=_PIXAI_CATEGORIES,
        recommended_filter=TagFilterRecommendation(
            global_threshold=0.20,
            category_thresholds={
                TagCategory.GENERAL: 0.17,
                TagCategory.CHARACTER: 0.27,
                TagCategory.COPYRIGHT: 0.24,
                TagCategory.STYLE: 0.15,
                TagCategory.META: 0.17,
                TagCategory.RATING: 0.41,
            },
        ),
    )
    implements = (LabelCatalogProvider,)
    notes = (
        ModelNote(
            title="Non-standard rating tags",
            message=(
                "Outputs rating tags as `rating:g`, `rating:s`, `rating:q`, and `rating:e` "
                "instead of `general`, `sensitive`, `questionable`, and `explicit`."
            ),
            level=NoteLevel.CAVEAT,
        ),
        ModelNote(
            title="Category Tags Info",
            message="The tags of the `style` category this model outputs are Danbooru artist tags.",
            level=NoteLevel.INFO,
        ),
    )

    variants = (
        ModelVariant(
            variant_id="original",
            description="Original checkpoint in full FP32.",
            backend=Backend.PYTORCH,
            artifacts=(
                ArtifactSpec(
                    id="model_pt",
                    name="model.safetensors",
                    role=FileRole.WEIGHTS,
                ),
                ArtifactSpec(
                    id="config",
                    name="config.json",
                    role=FileRole.CONFIG,
                ),
            ),
        ),
        ModelVariant(
            variant_id="bf16-mixed",
            backend=Backend.PYTORCH,
            description="Mixed precision checkpoint (BF16 backbone + FP32 head).",
            repo_id="DraconicDragon/pixai-tagger-v1.0-mixed-bf16",
            artifacts=(
                ArtifactSpec(
                    id="model_pt",
                    name="model.safetensors",
                    role=FileRole.WEIGHTS,
                ),
                ArtifactSpec(
                    id="config",
                    name="config.json",
                    role=FileRole.CONFIG,
                ),
            ),
        ),
    )

    catalog: LabelCatalog
    _raw_tag_names: list[str]
    _category_indices: dict[str, list[int]]

    def load_ancillary(self, artifacts: ArtifactMap) -> None:
        """Parse tags and category block boundaries directly from config.json."""
        config_path = artifacts.get("config")
        with config_path.open("r", encoding="utf-8") as f:
            cfg_data = json.load(f)

        self._raw_tag_names = cfg_data.get("tags", [])
        tags_split: list[list[Any]] = cfg_data.get("tags_split", [])

        self._category_indices = {}
        label_infos: list[LabelInfo] = []
        seen_categories: set[str] = set()

        curr_idx = 0
        for cat_raw, count in tags_split:
            cat_name = str(cat_raw).strip()
            seen_categories.add(cat_name)
            indices = list(range(curr_idx, curr_idx + count))
            self._category_indices[cat_name] = indices

            for idx in indices:
                tag_name = self._raw_tag_names[idx]
                label_infos.append(LabelInfo(index=idx, name=tag_name, category=cat_name))

            curr_idx += count

        self.catalog = LabelCatalog(labels=tuple(label_infos), categories=tuple(seen_categories))
        logger.info(
            "PixAI Tagger v1.0 vocabulary loaded: %d tags across %d categories",
            len(self._raw_tag_names),
            len(self._category_indices),
        )

    def build_runtime(self, artifacts: ArtifactMap, plan: ExecutionPlan) -> RuntimeExecutor:
        """Instantiate ViTDetCls from config.json and load safetensors weights."""
        if plan.backend != Backend.PYTORCH:
            raise ValueError(f"PixAI Tagger currently only supports PyTorch, got '{plan.backend}'.")

        config_path = artifacts.get("config")
        with config_path.open("r", encoding="utf-8") as f:
            cfg_dict = json.load(f)

        # Lazy import of the heavy model architecture
        from vibe.plugins.pixai_v1.model import ViTDetCls, ViTDetClsConfig

        cfg = ViTDetClsConfig(**cfg_dict)

        logger.info("Instantiating PixAI ViTDetCls architecture...")
        model = ViTDetCls(cfg)

        weights_path = artifacts.get("model_pt")
        from safetensors.torch import load_file

        logger.info("Loading PyTorch weights from %s...", weights_path)
        state_dict = load_file(str(weights_path), device="cpu")
        missing, unexpected = model.load_state_dict(state_dict, strict=True, assign=True)
        if missing or unexpected:
            logger.warning("PixAI load_state_dict: missing=%s, unexpected=%s", missing[:5], unexpected[:5])

        model.eval()
        backend = PyTorchBackend()
        backend.load(model, plan)
        return backend

    def preprocess(self, image: Any, request: InferenceRequest | None = None) -> Any:
        del request
        if self.active_backend == Backend.PYTORCH:
            return _preprocess_pixai_torch(image, target_size=1008)
        return _preprocess_pixai_pillow(image, target_size=1008)

    def postprocess(self, raw_output: Any) -> TagResult:
        probs = normalize_output_scores(
            raw_output,
            is_logits=True,
            expected_count=len(self._raw_tag_names),
        )
        return build_categorized_tag_result(self._raw_tag_names, probs, self._category_indices)
