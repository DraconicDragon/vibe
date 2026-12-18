from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import vibe
from vibe import ModelNote, ScoreResult
from vibe.backends.base import ArtifactMap, ArtifactSpec, Backend, FileRole
from vibe.metadata import ModelSpecs, OutputKind
from vibe.plugin_validator import PluginValidator
from vibe.plugins.dghs_aes import DGHSAesSwinV2Plugin
from vibe.plugins.pixai_v1.pixai_v1_plugin import PixAITaggerPlugin
from vibe.plugins.waifu_scorer import WaifuScorerMoasPlugin
from vibe.plugins.wd_tagger import WDEva02Plugin
from vibe.plugins.wdv4_animetimm import ATCaformerB36Plugin
from vibe.results import TagResult


def test_all_expected_models_registered() -> None:
    models = set(vibe.list_models())

    # Verify major families are registered
    assert "wd-eva02-large-v3" in models
    assert "at-caformer-b36-dbv4-full" in models
    assert "jtp-3" in models
    assert "pixai-tagger-v1.0" in models
    assert "waifu-scorer-v3" in models
    assert "dghs-aes-swinv2pv3-ls0.2" in models


def test_wd_tagger_load_ancillary_and_postprocess(tmp_path: Path) -> None:
    csv_file = tmp_path / "selected_tags.csv"
    csv_file.write_text(
        "name,category\n1girl,0\nsolo,0\nhatsune_miku,4\nsafe,9\n",
        encoding="utf-8",
    )

    plugin = WDEva02Plugin()
    artifacts = ArtifactMap(
        paths_by_id={"tag_list": csv_file},
        specs_by_id={"tag_list": ArtifactSpec(id="tag_list", name="selected_tags.csv", role=FileRole.TAG_LIST)},
    )
    plugin.load_ancillary(artifacts)

    assert plugin.catalog.names == ("1girl", "solo", "hatsune_miku", "safe")
    assert plugin._num_classes == 4

    # Postprocess logits -> sigmoid -> TagResult
    logits = np.array([[2.0, 1.0, 3.0, 5.0]], dtype=np.float32)
    plugin.bind_execution_state(type("Plan", (), {"backend": Backend.PYTORCH})())  # ty:ignore[invalid-argument-type]
    result = plugin.postprocess(logits)

    assert isinstance(result, TagResult)
    assert result.output_type == OutputKind.TAGS
    assert [e.tag for e in result.category("character")] == ["hatsune_miku"]
    assert [e.tag for e in result.category("rating")] == ["safe"]


def test_animetimm_load_ancillary_parses_thresholds(tmp_path: Path) -> None:
    csv_file = tmp_path / "selected_tags.csv"
    csv_file.write_text(
        "tag_id,name,category,best_threshold\n1,1girl,0,0.45\n2,safe,9,0.60\n",
        encoding="utf-8",
    )

    plugin = ATCaformerB36Plugin()
    artifacts = ArtifactMap(
        paths_by_id={"tag_list": csv_file},
        specs_by_id={"tag_list": ArtifactSpec(id="tag_list", name="selected_tags.csv", role=FileRole.TAG_LIST)},
    )
    plugin.load_ancillary(artifacts)

    assert plugin.catalog.names == ("1girl", "safe")
    assert plugin.thresholds.values == {"1girl": 0.45, "safe": 0.60}


def test_pixai_tagger_load_ancillary_splits(tmp_path: Path) -> None:
    config_file = tmp_path / "config.json"
    config_data = {
        "tags": ["1girl", "solo", "grea", "safe"],
        "tags_split": [["general", 2], ["character", 1], ["rating", 1]],
    }
    config_file.write_text(json.dumps(config_data), encoding="utf-8")

    plugin = PixAITaggerPlugin()
    artifacts = ArtifactMap(
        paths_by_id={"config": config_file},
        specs_by_id={"config": ArtifactSpec(id="config", name="config.json", role=FileRole.CONFIG)},
    )
    plugin.load_ancillary(artifacts)

    assert plugin.catalog.names == ("1girl", "solo", "grea", "safe")
    assert [info.name for info in plugin.catalog.by_category["character"]] == ["grea"]
    assert [info.name for info in plugin.catalog.by_category["general"]] == ["1girl", "solo"]


def test_dghs_aesthetic_descriptor_contracts() -> None:
    plugin = DGHSAesSwinV2Plugin()
    desc = plugin.describe()

    assert desc.output.kind == OutputKind.MULTI_SCORE
    assert "CalibrationProvider" in desc.capabilities
    assert "percentile" in desc.output.output_extras


def test_all_registered_plugins_pass_validator() -> None:
    vibe.model_registry.ensure_discovered()
    for mid in vibe.list_models():
        plugin_cls = vibe.model_registry.get(mid)
        assert PluginValidator.validate_plugin(plugin_cls) is True


def test_plugin_validator_rejects_invalid_notes() -> None:
    class _BrokenNotePlugin(PixAITaggerPlugin):
        notes = (ModelNote(title="   ", message="Empty title should fail"),)

    assert PluginValidator.validate_plugin(_BrokenNotePlugin) is False


def test_plugin_validator_validates_specs() -> None:
    class _ValidSpecsPlugin(PixAITaggerPlugin):
        specs = ModelSpecs(
            param_count=501_000_000,
            tag_count={"general": 20_000, "character": 10_800},
            cutoff_date="~2026-05",
            release_date="2026-06-15",
        )

    assert _ValidSpecsPlugin.specs.total_tags == 30_800
    assert _ValidSpecsPlugin.specs.tag_counts_by_category == {"general": 20_000, "character": 10_800}
    assert PluginValidator.validate_plugin(_ValidSpecsPlugin) is True

    class _BadDateSpecsPlugin(PixAITaggerPlugin):
        specs = ModelSpecs(cutoff_date="May 2026")

    assert PluginValidator.validate_plugin(_BadDateSpecsPlugin) is False

    class _BadCountSpecsPlugin(PixAITaggerPlugin):
        specs = ModelSpecs(param_count=0)

    assert PluginValidator.validate_plugin(_BadCountSpecsPlugin) is False

    class _BadTagMapPlugin(PixAITaggerPlugin):
        specs = ModelSpecs(tag_count={"general": -1})

    assert PluginValidator.validate_plugin(_BadTagMapPlugin) is False

    class _EmptyTagMapPlugin(PixAITaggerPlugin):
        specs = ModelSpecs(tag_count={})

    assert PluginValidator.validate_plugin(_EmptyTagMapPlugin) is False


def test_waifu_scorer_moas_ancillary_views_batching_and_calibration(tmp_path: Path) -> None:
    from PIL import Image

    moas_cfg_path = tmp_path / "moas_config.json"
    moas_cfg_path.write_text(
        json.dumps(
            {
                "dimension": 768,
                "views": 5,
                "head": {
                    "kind": "small",
                    "objective": "ordinal",
                    "fusion": "concat",
                    "normalization": "layer",
                    "dropout": 0.15,
                },
                "label_scale": [0.0, 0.15, 0.35, 0.5, 0.65, 0.85, 1.0],
                "calibration": {"x": [0.0, 0.5, 1.0], "y": [0.0, 0.6, 0.85]},
            }
        ),
        encoding="utf-8",
    )
    clip_prep_path = tmp_path / "preprocessor_config.json"
    clip_prep_path.write_text(
        json.dumps(
            {
                "do_resize": True,
                "size": {"shortest_edge": 224},
                "resample": 3,
                "do_center_crop": True,
                "crop_size": {"height": 224, "width": 224},
                "do_rescale": True,
                "do_normalize": True,
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711],
            }
        ),
        encoding="utf-8",
    )

    plugin = WaifuScorerMoasPlugin()
    desc = plugin.describe()
    assert desc.output.kind == OutputKind.SCORE
    assert "CalibrationProvider" in desc.capabilities
    assert "raw_score" in desc.output.output_extras

    artifacts = ArtifactMap(
        paths_by_id={"moas_config": moas_cfg_path, "clip_preprocessor": clip_prep_path},
        specs_by_id={
            "moas_config": ArtifactSpec(id="moas_config", name="config.json", role=FileRole.CONFIG),
            "clip_preprocessor": ArtifactSpec(
                id="clip_preprocessor", name="preprocessor_config.json", role=FileRole.CONFIG
            ),
        },
    )
    plugin.load_ancillary(artifacts)

    img = Image.new("RGB", (64, 32), (255, 0, 0))
    t1 = plugin.preprocess(img)
    t2 = plugin.preprocess(Image.new("RGB", (1, 1), (0, 255, 0)))
    assert tuple(t1.shape) == (1, 5, 3, 224, 224)
    assert tuple(t2.shape) == (1, 5, 3, 224, 224)

    collated = plugin.collate_batch([t1, t2])
    assert tuple(collated.shape) == (2, 5, 3, 224, 224)

    res = plugin.postprocess(np.array([[0.5]], dtype=np.float32))
    assert isinstance(res, ScoreResult)
    assert res.score_min == 0.0 and res.score_max == 1.0
    assert abs(res.score - 0.6) < 1e-6
    assert abs(res.normalized_score - 0.6) < 1e-6
    assert abs(res.extras["raw_score"] - 0.5) < 1e-6
