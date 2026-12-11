# Notes about the models:
# - Most or all models seem to allow dynamic input sizes even though they were trained
#   with specific ones like 384x384
#   - They won't error but will have lower accuracy

# NOTE: Dataset cutoff date is gathered from dataset_info.json version information

from __future__ import annotations

import logging
from typing import Any

from vibe.backends.base import (
    ArtifactMap,
    ArtifactSpec,
    Backend,
    FileRole,
    ModelIdentity,
    ModelPlugin,
    ModelVariant,
)
from vibe.contracts import LabelCatalogProvider, ThresholdProvider
from vibe.metadata import LabelCatalog, ModelProfile, ModelSpecs, TagFilterRecommendation, ThresholdTable
from vibe.model_profiles import build_tagger_profile
from vibe.plugins.shared.generic_timm_pipeline import TimmPipelineMixin
from vibe.plugins.shared.tagger_shared import (
    ParsedTagData,
    build_categorized_tag_result,
    load_tag_metadata,
    normalize_output_scores,
)
from vibe.results import TagResult
from vibe.tag_categories import DANBOORU_CATEGORY_LABELS, TagCategory

logger = logging.getLogger(__name__)

_ANIMETIMM_CATEGORIES = (
    TagCategory.RATING,
    TagCategory.GENERAL,
    TagCategory.CHARACTER,
)


def _build_animetimm_profile(
    recommended_filter: TagFilterRecommendation,
    categories: tuple[TagCategory, ...] = _ANIMETIMM_CATEGORIES,
) -> ModelProfile:
    return build_tagger_profile(
        categories=categories,
        recommended_filter=recommended_filter,
    )


class AnimeTimmBasePlugin(TimmPipelineMixin, ModelPlugin):
    """Shared implementation for AnimeTimm dbv4-full taggers."""

    family_name = "AnimeTimm Taggers (dbv4-full)"

    profile = build_tagger_profile(
        categories=_ANIMETIMM_CATEGORIES,
    )
    implements = (LabelCatalogProvider, ThresholdProvider)

    variants = (
        ModelVariant(
            backend=Backend.ONNX,
            artifacts=(
                ArtifactSpec(id="model_onnx", name="model.onnx", role=FileRole.WEIGHTS),
                ArtifactSpec(id="config", name="config.json", role=FileRole.CONFIG),
                ArtifactSpec(id="preprocess", name="preprocess.json", role=FileRole.CONFIG),
                ArtifactSpec(id="tag_list", name="selected_tags.csv", role=FileRole.TAG_LIST),
            ),
        ),
        ModelVariant(
            backend=Backend.PYTORCH,
            artifacts=(
                ArtifactSpec(id="model_pt", name="model.safetensors", role=FileRole.WEIGHTS),
                ArtifactSpec(id="config", name="config.json", role=FileRole.CONFIG),
                ArtifactSpec(id="preprocess", name="preprocess.json", role=FileRole.CONFIG),
                ArtifactSpec(id="tag_list", name="selected_tags.csv", role=FileRole.TAG_LIST),
            ),
        ),
    )

    catalog: LabelCatalog
    thresholds: ThresholdTable
    _tag_data: ParsedTagData

    def load_ancillary(self, artifacts: ArtifactMap) -> None:
        csv_path = artifacts.get("tag_list")
        logger.info("Loading AnimeTimm tag list from %s", csv_path)

        self._tag_data = load_tag_metadata(
            csv_path,
            category_labels=DANBOORU_CATEGORY_LABELS,
            namespace="danbooru",
        )
        self.catalog = self._tag_data.catalog
        self._num_classes = len(self._tag_data.raw_tag_names)

        # AnimeTimm models define best_threshold in CSV, but default fallback provided for safety
        if self._tag_data.thresholds is not None:
            self.thresholds = self._tag_data.thresholds
        else:
            self.thresholds = ThresholdTable(values={}, source="empty")

        config_path = artifacts.get_optional("config")
        preprocess_path = artifacts.get_optional("preprocess")
        if config_path:
            config = self.read_timm_config_json(config_path)
            self.prepare_timm_runtime_preprocess(config, preprocess_path)

        logger.info(
            "Loaded AnimeTimm tags for %s: total=%d thresholds=%d",
            self.identity.model_id,
            len(self._tag_data.raw_tag_names),
            len(self.thresholds.values),
        )

    def postprocess(self, raw_output: Any) -> TagResult:
        scores = normalize_output_scores(raw_output, is_logits=True, expected_count=len(self._tag_data.raw_tag_names))
        return build_categorized_tag_result(self._tag_data.raw_tag_names, scores, self._tag_data.category_indices)


# region Model Variants


class ATConvNextV2HugePlugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-convnextv2-huge-dbv4-full",
        display_name="AnimeTimm ConvNeXtV2 Huge",
        description="Danbooru v4-full tagger using the AnimeTimm ConvNeXtV2 Huge architecture.",
    )
    specs = ModelSpecs(
        param_count=692_617_532,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-10-22",
    )
    default_repo_id = "animetimm/convnextv2_huge.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.38,
            category_thresholds={
                TagCategory.CHARACTER: 0.51,
                TagCategory.RATING: 0.24,
            },
        )
    )

    # ConvNeXtV2 Huge repository only provides PyTorch safetensors
    variants = (
        ModelVariant(
            backend=Backend.PYTORCH,
            artifacts=(
                ArtifactSpec(id="model_pt", name="model.safetensors", role=FileRole.WEIGHTS),
                ArtifactSpec(id="config", name="config.json", role=FileRole.CONFIG),
                ArtifactSpec(id="preprocess", name="preprocess.json", role=FileRole.CONFIG, required=False),
                ArtifactSpec(id="tag_list", name="selected_tags.csv", role=FileRole.TAG_LIST),
            ),
        ),
    )


class ATCaformerB36Plugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-caformer-b36-dbv4-full",
        display_name="AnimeTimm CaFormer B36",
        description="Danbooru v4-full tagger using the AnimeTimm CaFormer B36 architecture.",
    )
    specs = ModelSpecs(
        param_count=134_019_362,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-05-30",
    )
    default_repo_id = "animetimm/caformer_b36.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.39,
            category_thresholds={TagCategory.CHARACTER: 0.47},
        )
    )


class ATCaformerM36Plugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-caformer-m36-dbv4-full",
        display_name="AnimeTimm CaFormer M36",
        description="Danbooru v4-full tagger using the AnimeTimm CaFormer M36 architecture.",
    )
    specs = ModelSpecs(
        param_count=82_657_058,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-05-30",
    )
    default_repo_id = "animetimm/caformer_m36.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.37,
            category_thresholds={
                TagCategory.CHARACTER: 0.45,
                TagCategory.RATING: 0.40,
            },
        )
    )


class ATCaformerS36Plugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-caformer-s36-dbv4-full",
        display_name="AnimeTimm CaFormer S36",
        description="Danbooru v4-full tagger using the AnimeTimm CaFormer S36 architecture.",
    )
    specs = ModelSpecs(
        param_count=62_811_426,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-05-30",
    )
    default_repo_id = "animetimm/caformer_s36.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.37,
            category_thresholds={
                TagCategory.CHARACTER: 0.49,
                TagCategory.RATING: 0.39,
            },
        )
    )


class ATCaformerS18Plugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-caformer-s18-dbv4-full",
        display_name="AnimeTimm CaFormer S18",
        description="Danbooru v4-full tagger using the AnimeTimm CaFormer S18 architecture.",
    )
    specs = ModelSpecs(
        param_count=49_855_980,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-09-11",
    )
    default_repo_id = "animetimm/caformer_s18.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.35,
            category_thresholds={
                TagCategory.CHARACTER: 0.43,
                TagCategory.RATING: 0.38,
            },
        )
    )


class ATConvNextBasePlugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-convnext-base-dbv4-full",
        display_name="AnimeTimm ConvNeXt Base",
        description="Danbooru v4-full tagger using the AnimeTimm ConvNeXt Base architecture.",
    )
    specs = ModelSpecs(
        param_count=100_354_364,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-05-30",
    )
    default_repo_id = "animetimm/convnext_base.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.40,
            category_thresholds={TagCategory.CHARACTER: 0.66},
        )
    )


class ATEva02LargePatch14448Plugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-eva02-large-patch14-448-dbv4-full",
        display_name="AnimeTimm Eva02 Large Patch14 448",
        description="Danbooru v4-full tagger using the AnimeTimm Eva02 Large Patch14 448 architecture.",
    )
    specs = ModelSpecs(
        param_count=316_843_132,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-05-30",
    )
    default_repo_id = "animetimm/eva02_large_patch14_448.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.39,
            category_thresholds={
                TagCategory.CHARACTER: 0.61,
                TagCategory.RATING: 0.38,
            },
        )
    )


class ATMobileNetV3Large100Plugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-mobilenetv3-large-100-dbv4-full",
        display_name="AnimeTimm MobileNetV3 Large 100",
        description="Danbooru v4-full tagger using the AnimeTimm MobileNetV3 Large 100 architecture.",
    )
    specs = ModelSpecs(
        param_count=20_183_788,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-05-30",
    )
    default_repo_id = "animetimm/mobilenetv3_large_100.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.27,
            category_thresholds={
                TagCategory.CHARACTER: 0.33,
                TagCategory.RATING: 0.37,
            },
        )
    )


class ATMobileNetV3Large150dPlugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-mobilenetv3-large-150d-dbv4-full",
        display_name="AnimeTimm MobileNetV3 Large 150d",
        description="Danbooru v4-full tagger using the AnimeTimm MobileNetV3 Large 150d architecture.",
    )
    specs = ModelSpecs(
        param_count=29_323_076,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-05-30",
    )
    default_repo_id = "animetimm/mobilenetv3_large_150d.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.31,
            category_thresholds={
                TagCategory.CHARACTER: 0.37,
                TagCategory.RATING: 0.37,
            },
        )
    )


class ATMobileNetV4ConvAaLargePlugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-mobilenetv4-conv-aa-large-dbv4-full",
        display_name="AnimeTimm MobileNetV4 Conv AA Large",
        description="Danbooru v4-full tagger using the AnimeTimm MobileNetV4 Conv AA Large architecture.",
    )
    specs = ModelSpecs(
        param_count=47_291_620,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-05-30",
    )
    default_repo_id = "animetimm/mobilenetv4_conv_aa_large.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.33,
            category_thresholds={
                TagCategory.CHARACTER: 0.42,
                TagCategory.RATING: 0.38,
            },
        )
    )


class ATMobileNetV4ConvSmallPlugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-mobilenetv4-conv-small-dbv4-full",
        display_name="AnimeTimm MobileNetV4 Conv Small",
        description="Danbooru v4-full tagger using the AnimeTimm MobileNetV4 Conv Small architecture.",
    )
    specs = ModelSpecs(
        param_count=18_474_780,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-05-30",
    )
    default_repo_id = "animetimm/mobilenetv4_conv_small.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.28,
            category_thresholds={
                TagCategory.CHARACTER: 0.32,
                TagCategory.RATING: 0.37,
            },
        )
    )


class ATMobileNetV4ConvSmall050Plugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-mobilenetv4-conv-small-050-dbv4-full",
        display_name="AnimeTimm MobileNetV4 Conv Small 050",
        description="Danbooru v4-full tagger using the AnimeTimm MobileNetV4 Conv Small 050 architecture.",
    )
    specs = ModelSpecs(
        param_count=16_939_708,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-09-14",
    )
    default_repo_id = "animetimm/mobilenetv4_conv_small_050.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.16,
            category_thresholds={
                TagCategory.CHARACTER: 0.14,
                TagCategory.RATING: 0.34,
            },
        )
    )


class ATResNet101Plugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-resnet101-dbv4-full",
        display_name="AnimeTimm ResNet101",
        description="Danbooru v4-full tagger using the AnimeTimm ResNet101 architecture.",
    )
    specs = ModelSpecs(
        param_count=68_063_484,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-09-26",
    )
    default_repo_id = "animetimm/resnet101.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.33,
            category_thresholds={
                TagCategory.CHARACTER: 0.49,
                TagCategory.RATING: 0.40,
            },
        )
    )


class ATResNet152Plugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-resnet152-dbv4-full",
        display_name="AnimeTimm ResNet152",
        description="Danbooru v4-full tagger using the AnimeTimm ResNet152 architecture.",
    )
    specs = ModelSpecs(
        param_count=83_707_132,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-09-23",
    )
    default_repo_id = "animetimm/resnet152.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.35,
            category_thresholds={
                TagCategory.CHARACTER: 0.48,
                TagCategory.RATING: 0.38,
            },
        )
    )


class ATResNet18Plugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-resnet18-dbv4-full",
        display_name="AnimeTimm ResNet18",
        description="Danbooru v4-full tagger using the AnimeTimm ResNet18 architecture.",
    )
    specs = ModelSpecs(
        param_count=17_576_700,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-09-29",
    )
    default_repo_id = "animetimm/resnet18.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.30,
            category_thresholds={
                TagCategory.CHARACTER: 0.48,
                TagCategory.RATING: 0.38,
            },
        )
    )


class ATResNet34Plugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-resnet34-dbv4-full",
        display_name="AnimeTimm ResNet34",
        description="Danbooru v4-full tagger using the AnimeTimm ResNet34 architecture.",
    )
    specs = ModelSpecs(
        param_count=27_684_860,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-09-26",
    )
    default_repo_id = "animetimm/resnet34.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.32,
            category_thresholds={
                TagCategory.CHARACTER: 0.48,
                TagCategory.RATING: 0.37,
            },
        )
    )


class ATResNet50Plugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-resnet50-dbv4-full",
        display_name="AnimeTimm ResNet50",
        description="Danbooru v4-full tagger using the AnimeTimm ResNet50 architecture.",
    )
    specs = ModelSpecs(
        param_count=49_071_356,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-09-18",
    )
    default_repo_id = "animetimm/resnet50.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.34,
            category_thresholds={
                TagCategory.CHARACTER: 0.53,
                TagCategory.RATING: 0.37,
            },
        )
    )


class ATSwinV2BaseWindow8256Plugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-swinv2-base-window8-256-dbv4-full",
        display_name="AnimeTimm SwinV2 Base Window8 256",
        description="Danbooru v4-full tagger using the AnimeTimm SwinV2 Base Window8 256 architecture.",
    )
    specs = ModelSpecs(
        param_count=99_681_716,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-05-30",
    )
    default_repo_id = "animetimm/swinv2_base_window8_256.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.41,
            category_thresholds={TagCategory.CHARACTER: 0.59},
        )
    )


class ATVitBasePatch16224Plugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-vit-base-patch16-224-dbv4-full",
        display_name="AnimeTimm ViT Base Patch16 224",
        description="Danbooru v4-full tagger using the AnimeTimm ViT Base Patch16 224 architecture.",
    )
    specs = ModelSpecs(
        param_count=95_842_748,
        tag_count={TagCategory.CHARACTER: 3247, TagCategory.GENERAL: 9225, TagCategory.RATING: 4},
        cutoff_date="2025-05-03",
        release_date="2025-05-30",
    )
    default_repo_id = "animetimm/vit_base_patch16_224.dbv4-full"
    profile = _build_animetimm_profile(
        TagFilterRecommendation(
            global_threshold=0.38,
            category_thresholds={
                TagCategory.CHARACTER: 0.57,
                TagCategory.RATING: 0.39,
            },
        )
    )


class ATSwinV2BaseWindow8256Dbv4aPlugin(AnimeTimmBasePlugin):
    identity = ModelIdentity(
        model_id="at-swinv2-base-window8-256-dbv4a-full",
        display_name="AnimeTimm SwinV2 Base Window8 256 (artist tags only)",
        description="Danbooru tagger using the AnimeTimm SwinV2 Base Window8 256 architecture. Trained with artist tags only.",
    )
    specs = ModelSpecs(
        param_count=87_560_066,
        tag_count={TagCategory.ARTIST: 650},
        cutoff_date="~2025-05", # Can't access dataset so just assuming its the same as other dbv4-full but filtered
        release_date="2025-11-05",
    )
    default_repo_id = "animetimm/swinv2_base_window8_256.dbv4a-full"
    profile = build_tagger_profile(
        categories=(TagCategory.ARTIST,),
        recommended_filter=TagFilterRecommendation(
            global_threshold=0.67,
        ),
    )


# endregion Model Variants
