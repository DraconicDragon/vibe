import logging
import re
from collections.abc import Mapping

from pydantic import BaseModel

from vibe.backends.base import ModelPlugin
from vibe.contracts import ALL_CAPABILITY_PROTOCOLS
from vibe.metadata import ModelNote, ModelSpecs, NoteLevel, OutputKind
from vibe.results import ModelResult

logger = logging.getLogger(__name__)

_SPEC_DATE_RE = re.compile(r"^~?\d{4}(?:-\d{2}(?:-\d{2})?)?$")


class PluginValidator:
    """Audits plugins for metadata correctness and runtime sync."""

    @classmethod
    def validate_plugin(cls, plugin_cls: type[ModelPlugin], sample_result: ModelResult | None = None) -> bool:
        model_id = plugin_cls.identity.model_id if getattr(plugin_cls, "identity", None) else plugin_cls.__name__
        profile = getattr(plugin_cls, "profile", None)
        success = True

        def _fail(msg: str) -> None:
            nonlocal success
            success = False
            logger.error("[%s] VALIDATION FAILED: %s", model_id, msg)

        if not profile:
            _fail("Plugin is missing a 'profile' declaration.")
            return False

        out_spec = profile.output_spec

        if out_spec.kind == OutputKind.SCORE and out_spec.entry_extras:
            _fail("Model outputs SCORE but declared entry_extras. Use output_extras instead.")

        for s in plugin_cls.settings:
            if not s.id:
                _fail("Encountered SettingGroupSpec with empty ID.")
            if not (isinstance(s.model_type, type) and issubclass(s.model_type, BaseModel)):
                _fail(f"Setting '{s.id}' model_type must be a subclass of pydantic.BaseModel.")
            try:
                s.json_schema()
            except Exception as exc:
                _fail(f"Setting '{s.id}' failed to generate JSON schema: {exc}")

        implements = getattr(plugin_cls, "implements", ())
        if not isinstance(implements, tuple):
            _fail("'implements' must be a tuple of Protocol types.")
        else:
            for proto in implements:
                if proto not in ALL_CAPABILITY_PROTOCOLS:
                    _fail(
                        f"Declared protocol {getattr(proto, '__name__', str(proto))} is not a known capability protocol."
                    )

        notes = getattr(plugin_cls, "notes", ())
        if not isinstance(notes, tuple):
            _fail("'notes' must be a tuple of ModelNote instances.")
        else:
            for note in notes:
                if not isinstance(note, ModelNote):
                    _fail(f"Entry in 'notes' must be a ModelNote, got {type(note).__name__}.")
                    continue
                if not note.title.strip():
                    _fail("Encountered ModelNote with empty title.")
                if not note.message.strip():
                    _fail(f"ModelNote '{note.title}' has an empty message.")
                if not isinstance(note.level, NoteLevel):
                    _fail(f"ModelNote '{note.title}' has invalid level {note.level!r}.")

        specs = getattr(plugin_cls, "specs", ModelSpecs())
        if not isinstance(specs, ModelSpecs):
            _fail(f"'specs' must be a ModelSpecs instance, got {type(specs).__name__}.")
        else:
            if specs.param_count is not None and (
                isinstance(specs.param_count, bool) or not isinstance(specs.param_count, int) or specs.param_count <= 0
            ):
                _fail(f"ModelSpecs.param_count must be a positive int, got {specs.param_count!r}.")

            if specs.tag_count is not None:
                if isinstance(specs.tag_count, Mapping):
                    if not specs.tag_count:
                        _fail("ModelSpecs.tag_count mapping must not be empty.")
                    else:
                        total = 0
                        for cat_key, cat_count in specs.tag_count.items():
                            if not isinstance(cat_key, str) or not cat_key.strip():
                                _fail(f"ModelSpecs.tag_count category key must be a non-empty string, got {cat_key!r}.")
                            if isinstance(cat_count, bool) or not isinstance(cat_count, int) or cat_count < 0:
                                _fail(
                                    f"ModelSpecs.tag_count[{cat_key!r}] must be a non-negative int, got {cat_count!r}."
                                )
                            else:
                                total += cat_count
                        if total <= 0:
                            _fail("ModelSpecs.tag_count mapping must sum to > 0.")
                elif isinstance(specs.tag_count, bool) or not isinstance(specs.tag_count, int) or specs.tag_count <= 0:
                    _fail(f"ModelSpecs.tag_count must be a positive int or category mapping, got {specs.tag_count!r}.")

            for attr_name in ("cutoff_date", "release_date"):
                date_val = getattr(specs, attr_name)
                if date_val is not None and (
                    not isinstance(date_val, str) or date_val != date_val.strip() or not _SPEC_DATE_RE.match(date_val)
                ):
                    _fail(
                        f"ModelSpecs.{attr_name} must match YYYY, YYYY-MM, or YYYY-MM-DD "
                        f"(with optional '~' prefix), got {date_val!r}."
                    )

        if sample_result is not None and sample_result.output_type != out_spec.kind:
            _fail(f"Declared output kind '{out_spec.kind.value}', but returned '{sample_result.output_type.value}'.")

        if success:
            logger.info("[%s] Validation passed.", model_id)

        return success
