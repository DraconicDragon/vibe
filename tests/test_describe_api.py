from __future__ import annotations

import vibe
from vibe.metadata import ModelDescriptor, ModelNote, ModelSpecs, NoteLevel, OutputKind


def test_describe_returns_typed_model_descriptor() -> None:
    desc = vibe.describe("wd-eva02-large-v3")

    assert isinstance(desc, ModelDescriptor)
    assert desc.identity.model_id == "wd-eva02-large-v3"
    assert desc.family_name == "SmilingWolf WD Taggers"
    assert "tagger" in desc.model_types
    assert "LabelCatalogProvider" in desc.capabilities
    assert desc.output.kind == OutputKind.TAGS
    assert desc.notes == ()

    # Check variants
    assert len(desc.variants) >= 1
    artifact_ids = {art.id for v in desc.variants for art in v.artifacts}
    assert "tag_list" in artifact_ids
    assert isinstance(desc.specs, ModelSpecs)
    assert desc.specs == ModelSpecs(
        param_count=315_187_757,
        tag_count={"character": 2751, "general": 8106, "rating": 4},
        cutoff_date="2024-02-28",
        release_date="2024-07-28",
    )


def test_describe_all_returns_valid_descriptors() -> None:
    descriptors = vibe.describe_all()

    assert descriptors
    assert all(isinstance(d, ModelDescriptor) for d in descriptors)

    model_ids = {d.identity.model_id for d in descriptors}
    assert "wd-eva02-large-v3" in model_ids
    assert "jtp-3" in model_ids
    assert "waifu-scorer-v3" in model_ids


def test_describe_to_dict_serialization() -> None:
    desc = vibe.describe("wd-eva02-large-v3")
    serialized = desc.to_dict()

    assert isinstance(serialized, dict)
    assert serialized["schema_version"] == "1.0.0"
    assert serialized["identity"]["model_id"] == "wd-eva02-large-v3"
    assert serialized["output"]["kind"] == "tags"
    assert "general" in serialized["output"]["categories"]
    assert serialized["notes"] == []
    assert serialized["specs"] == {
        "param_count": 315_187_757,
        "tag_count": {"character": 2751, "general": 8106, "rating": 4},
        "total_tags": 10_861,
        "cutoff_date": "2024-02-28",
        "release_date": "2024-07-28",
    }
    assert isinstance(serialized["variants"], list)

    first_variant = serialized["variants"][0]
    assert "backend" in first_variant
    assert "artifacts" in first_variant
    assert any(a["id"] == "tag_list" for a in first_variant["artifacts"])
    


def test_describe_includes_model_notes() -> None:
    pixai = vibe.describe("pixai-tagger-v1.0")
    assert any(isinstance(n, ModelNote) and n.level == NoteLevel.CAVEAT for n in pixai.notes)
    pixai_dict = pixai.to_dict()
    assert pixai_dict["notes"][0]["level"] == "caveat"
    assert "rating:g" in pixai_dict["notes"][0]["message"]

    taggerine = vibe.describe("taggerine")
    assert any(isinstance(n, ModelNote) and n.level == NoteLevel.TECHNICAL for n in taggerine.notes)
