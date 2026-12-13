"""
Execution runners, pipelined batch processing, and postprocessing auditing for inference sessions.
"""

from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from collections.abc import Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

from vibe.backends.base import Backend, ModelPlugin, RuntimeExecutor
from vibe.exceptions import InferenceCancelled, SessionError
from vibe.image_loading import ImageFallbackLoader, NormalizedInput, iter_raw_chunks, load_image_if_path
from vibe.results import (
    InferenceErrorItem,
    InferenceResult,
    InferenceResultItem,
    ModelResult,
    is_multi_score_result,
    is_tag_result,
)
from vibe.settings import InferenceRequest

logger = logging.getLogger(__name__)

_PIPELINE_SENTINEL = object()


def _fmt_shape(value: Any) -> Any:
    return getattr(value, "shape", None)


def _fmt_dtype(value: Any) -> Any:
    return getattr(value, "dtype", None)


def _fmt_refs(refs: list[Any]) -> list[str]:
    """Compactly format batch refs for DEBUG logs."""
    out: list[str] = []
    for r in refs:
        if isinstance(r, str) and len(r) >= 16:
            out.append(r[:8])
        elif isinstance(r, tuple) and r and isinstance(r[0], str) and len(r[0]) >= 16:
            out.append(f"{r[0][:8]}:{':'.join(str(x) for x in r[1:])}")
        else:
            out.append(str(r))
    return out


class SessionRunnerState:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.lock = threading.RLock()
        self.run_state_lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.run_active = False
        self.metadata_audited = False
        self._warned_keys: set[str] = set()

    def warn_once(self, key: str, message: str, level: int = logging.WARNING) -> None:
        """Log a message exactly once for the lifetime of this session state."""
        with self.lock:
            if key in self._warned_keys:
                return
            self._warned_keys.add(key)
        logger.log(level, message)

    def start_run(self) -> None:
        with self.run_state_lock:
            self.run_active = True
            self.cancel_event.clear()
        logger.debug("Run state -> active for model_id=%s", self.model_id)

    def finish_run(self) -> None:
        with self.run_state_lock:
            self.run_active = False
            self.cancel_event.clear()
        logger.debug("Run state -> idle for model_id=%s", self.model_id)

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            logger.warning("Inference cancelled before completing current step model_id=%s", self.model_id)
            raise InferenceCancelled("Inference cancelled by user request.")

    def cancel(self) -> bool:
        with self.run_state_lock:
            if not self.run_active:
                return False
        self.cancel_event.set()
        logger.warning("Cancellation requested for model_id=%s", self.model_id)
        return True

    @property
    def is_running(self) -> bool:
        with self.run_state_lock:
            return self.run_active

    @property
    def is_cancellation_requested(self) -> bool:
        return self.cancel_event.is_set()


@contextmanager
def execution_boundary(operation: str, state: SessionRunnerState) -> Iterator[None]:
    """
    Guards execution steps:
    1. Always lets InferenceCancelled and existing SessionError pass through untouched.
    2. If an internal exception occurs while cancellation was requested,
       re-checks state and raises InferenceCancelled instead of SessionError.
    3. Wraps true runtime failures into SessionError.
    """
    try:
        yield
    except (InferenceCancelled, SessionError):
        raise
    except Exception as exc:
        if state.is_cancellation_requested:
            state.check_cancelled()
        raise SessionError(f"{operation} failed for model '{state.model_id}': {exc}") from exc


class InferenceEngine:
    def __init__(
        self,
        plugin: ModelPlugin,
        backend_instance: RuntimeExecutor,
        state: SessionRunnerState,
    ) -> None:
        self.plugin = plugin
        self.backend_instance = backend_instance
        self.model_id = plugin.identity.model_id
        self.state = state

    @property
    def is_cpu_device(self) -> bool:
        """Return True if the active backend is running on CPU."""
        device = getattr(self.backend_instance, "device", None)
        if isinstance(device, str):
            return device == "cpu"

        providers = getattr(self.backend_instance, "providers", None)
        return bool(providers and providers[0] == "CPUExecutionProvider")

    def execute_single(
        self,
        image: Any,
        request: InferenceRequest | None = None,
    ) -> ModelResult:
        with execution_boundary("Preprocessing", self.state):
            tensor = self.plugin.preprocess(image, request=request)
            logger.debug("Preprocess output shape=%s dtype=%s", _fmt_shape(tensor), _fmt_dtype(tensor))

        return self.execute_tensor(tensor)

    def execute_tensor(self, tensor: Any) -> ModelResult:
        with execution_boundary("Inference", self.state):
            raw_output = self.backend_instance.run(tensor)
            logger.debug("Raw backend output shape=%s dtype=%s", _fmt_shape(raw_output), _fmt_dtype(raw_output))

        return self.postprocess_and_audit(raw_output)

    def postprocess_and_audit(self, raw_output: Any) -> ModelResult:
        """Handles postprocessing and runtime metadata auditing."""
        with execution_boundary("Postprocessing", self.state):
            result = self.plugin.postprocess(raw_output)

        if not self.state.metadata_audited:
            out_spec = self.plugin.profile.output_spec

            # 1. Audit Output Type
            if result.output_type != out_spec.kind:
                self.state.warn_once(
                    key=f"metadata-type-{self.model_id}",
                    message=(
                        f"Metadata mismatch for model '{self.model_id}': declared output kind "
                        f"is '{out_spec.kind.value}', but postprocess returned '{result.output_type.value}'."
                    ),
                    level=logging.ERROR,
                )

            # 2. Audit Output Extras
            plugin_extras = set(result.extras.keys())
            undocumented_plugin_extras = plugin_extras - set(out_spec.output_extras.keys())
            if undocumented_plugin_extras:
                self.state.warn_once(
                    key=f"metadata-plugin-extras-{self.model_id}",
                    message=(
                        f"Metadata mismatch for model '{self.model_id}': plugin postprocess returned undocumented "
                        f"top-level extras {undocumented_plugin_extras}."
                    ),
                    level=logging.ERROR,
                )

            # 3. Audit Entry Extras (executed only once per session)
            plugin_entry_extras: set[str] = set()
            if is_tag_result(result):
                for entries in result.categories.values():
                    for entry in entries:
                        plugin_entry_extras.update(entry.extras.keys())
            elif is_multi_score_result(result):
                for entry in result.entries:
                    plugin_entry_extras.update(entry.extras.keys())

            undocumented_plugin_entry_extras = plugin_entry_extras - set(out_spec.entry_extras.keys())
            if undocumented_plugin_entry_extras:
                self.state.warn_once(
                    key=f"metadata-plugin-entry-extras-{self.model_id}",
                    message=(
                        f"Metadata mismatch for model '{self.model_id}': plugin postprocess returned undocumented "
                        f"entry extras {undocumented_plugin_entry_extras}."
                    ),
                    level=logging.ERROR,
                )

            self.state.metadata_audited = True

        return result


# region Batch Pipeline


@dataclass(slots=True)
class _ItemLoadFailure:
    """Internal marker for a single failed item when `on_item_error='record'`."""

    index: int
    ref: Any
    error_type: str
    message: str
    exception: Exception


@dataclass(slots=True)
class PreparedBatch:
    """Preprocessed and collated batch ready for execution."""

    start_index: int
    batch_tensor: Any | None
    chunk_tensors: list[Any] | None
    refs: list[Any]
    indices: list[int]
    item_count: int
    errors: list[InferenceErrorItem]


class BatchPipeline:
    """
    Double-buffered producer-consumer pipeline.
    Preprocesses and collates batch N+1 in the background while the GPU computes batch N.
    """

    def __init__(
        self,
        runner: BatchRunner,
        method: Literal["true", "sequential"],
        fallback_to_sequential: bool,
        request: InferenceRequest | None,
        batch_size: int,
        prefetch_batches: int = 2,
        on_item_error: Literal["raise", "record"] = "raise",
        image_fallback_loader: ImageFallbackLoader | None = None,
    ) -> None:
        self.runner = runner
        self.engine = runner.engine
        self.state = runner.state
        self.method = method
        self.fallback_to_sequential = fallback_to_sequential
        self.request = request
        self.batch_size = batch_size
        self.prefetch_batches = max(1, prefetch_batches)
        self.on_item_error = on_item_error
        self.image_fallback_loader = image_fallback_loader

        # Intra-batch multi-core scaling for CPU preprocessing
        cpu_count = os.cpu_count() or 4
        self.num_workers = 1 if batch_size == 1 else min(cpu_count, batch_size, 8)

        # Note: torch.set_num_threads is process-global. If an accelerator model and a CPU
        # model run concurrently in the same process, CPU inference will be throttled to 1 thread.
        self.should_throttle_threads = (not self.engine.is_cpu_device) and (self.num_workers > 1)

    def _producer_thread(
        self,
        q: queue.Queue[PreparedBatch | Exception | object],
        stop_event: threading.Event,
        norm: NormalizedInput,
    ) -> None:
        """Background worker thread that runs load, preprocess, and collate."""

        def _init_worker() -> None:
            if self.should_throttle_threads:
                torch_mod = sys.modules.get("torch")
                if torch_mod is not None:
                    torch_mod.set_num_threads(1)

        def _load_and_preprocess(task: tuple[int, Any, Any]) -> Any:
            global_idx, val, ref = task
            self.state.check_cancelled()
            try:
                img = load_image_if_path(
                    val,
                    index=global_idx,
                    error_cls=SessionError,
                    fallback_loader=self.image_fallback_loader,
                )
                self.state.check_cancelled()
                with execution_boundary("Preprocessing", self.state):
                    return self.engine.plugin.preprocess(img, request=self.request)
            except InferenceCancelled:
                raise
            except Exception as exc:
                if self.on_item_error == "record":
                    cause = exc.__cause__ if exc.__cause__ is not None else exc
                    return _ItemLoadFailure(
                        index=global_idx,
                        ref=ref,
                        error_type=type(cause).__name__,
                        message=str(exc),
                        exception=exc,
                    )
                raise

        try:
            with ThreadPoolExecutor(
                max_workers=self.num_workers,
                thread_name_prefix=f"vibe-prep-{self.engine.model_id}",
                initializer=_init_worker,
            ) as pool:
                for start_idx, raw_values, chunk_refs in iter_raw_chunks(norm, self.batch_size, error_cls=SessionError):
                    if stop_event.is_set() or self.state.is_cancellation_requested:
                        break

                    # Construct tasks with pre-computed indices
                    tasks = [(start_idx + i, val, chunk_refs[i]) for i, val in enumerate(raw_values)]

                    # Preprocess images (parallel across pool if batch_size > 1)
                    if len(tasks) == 1:
                        raw_results = [_load_and_preprocess(tasks[0])]
                    else:
                        raw_results = list(pool.map(_load_and_preprocess, tasks))

                    if stop_event.is_set() or self.state.is_cancellation_requested:
                        break

                    chunk_tensors: list[Any] = []
                    valid_refs: list[Any] = []
                    valid_indices: list[int] = []
                    batch_errors: list[InferenceErrorItem] = []

                    for res_or_err, (global_idx, _val, ref) in zip(raw_results, tasks, strict=True):
                        if isinstance(res_or_err, _ItemLoadFailure):
                            batch_errors.append(
                                InferenceErrorItem(
                                    index=res_or_err.index,
                                    error_type=res_or_err.error_type,
                                    message=res_or_err.message,
                                    input_ref=res_or_err.ref,
                                    exception=res_or_err.exception,
                                )
                            )
                        else:
                            chunk_tensors.append(res_or_err)
                            valid_refs.append(ref)
                            valid_indices.append(global_idx)

                    batch_tensor = None
                    if chunk_tensors and self.method == "true" and not self.runner._batching_disabled:
                        try:
                            batch_tensor = self.engine.plugin.collate_batch(chunk_tensors)
                        except Exception as exc:
                            if not self.fallback_to_sequential:
                                raise SessionError(
                                    f"Could not collate batch for model '{self.engine.model_id}': {exc}"
                                ) from exc
                            batch_tensor = None  # Fallback to sequential execution

                    # Retain chunk_tensors only when batching wasn't collated;
                    # run()-time fallback splits batch_tensor lazily via split_batch().
                    saved_chunk_tensors = chunk_tensors if (chunk_tensors and batch_tensor is None) else None

                    prepared = PreparedBatch(
                        start_index=start_idx,
                        batch_tensor=batch_tensor,
                        chunk_tensors=saved_chunk_tensors,
                        refs=valid_refs,
                        indices=valid_indices,
                        item_count=len(chunk_tensors),
                        errors=batch_errors,
                    )
                    if batch_tensor is not None:
                        del chunk_tensors, saved_chunk_tensors

                    while not stop_event.is_set() and not self.state.is_cancellation_requested:
                        try:
                            q.put(prepared, timeout=0.1)
                            break
                        except queue.Full:
                            continue

        except Exception as exc:
            if not stop_event.is_set():
                while not stop_event.is_set():
                    try:
                        q.put(exc, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        finally:
            while not stop_event.is_set():
                try:
                    q.put(_PIPELINE_SENTINEL, timeout=0.1)
                    break
                except queue.Full:
                    if stop_event.is_set():
                        break

    def _extract_sequential_tensors(self, batch: PreparedBatch) -> list[Any] | None:
        if batch.chunk_tensors is not None:
            return batch.chunk_tensors
        if batch.batch_tensor is not None:
            try:
                return self.engine.plugin.split_batch(batch.batch_tensor, batch.item_count)
            except Exception:
                return None
        return None

    def stream_batches(self, norm: NormalizedInput) -> Generator[InferenceResult, None, None]:
        """Main consumer generator running GPU forward pass and postprocessing."""
        orig_threads = None
        if self.should_throttle_threads:
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None:
                orig_threads = torch_mod.get_num_threads()

        q: queue.Queue[PreparedBatch | Exception | object] = queue.Queue(maxsize=self.prefetch_batches)
        stop_event = threading.Event()
        total_inputs = norm.total

        producer = threading.Thread(
            target=self._producer_thread,
            args=(q, stop_event, norm),
            name=f"vibe-pipeline-{self.engine.model_id}",
            daemon=True,
        )
        producer.start()

        logged_first_batch = False
        try:
            while True:
                self.state.check_cancelled()

                item = None
                while not stop_event.is_set():
                    self.state.check_cancelled()
                    try:
                        item = q.get(timeout=0.05)
                        break
                    except queue.Empty:
                        continue

                if item is None or item is _PIPELINE_SENTINEL:
                    break
                if isinstance(item, Exception):
                    raise item

                # Narrow type for type checkers
                assert isinstance(item, PreparedBatch)
                batch = item

                start = batch.start_index
                refs = batch.refs
                indices = batch.indices
                count = batch.item_count
                batch_t0 = time.perf_counter()

                if count == 0:
                    yield InferenceResult(total_inputs=total_inputs, items=[], errors=batch.errors)
                    continue

                if not logged_first_batch:
                    sample_tensor = (
                        batch.batch_tensor
                        if batch.batch_tensor is not None
                        else (batch.chunk_tensors[0] if batch.chunk_tensors else None)
                    )
                    method = (
                        "true"
                        if batch.batch_tensor is not None and not self.runner._batching_disabled
                        else "sequential"
                    )
                    logger.debug(
                        "First batch ready model_id=%s method=%s count=%d shape=%s dtype=%s",
                        self.engine.model_id,
                        method,
                        count,
                        _fmt_shape(sample_tensor),
                        _fmt_dtype(sample_tensor),
                    )
                    logged_first_batch = True

                # GPU / Accelerator Execution
                if batch.batch_tensor is not None and not self.runner._batching_disabled:
                    try:
                        with execution_boundary("Inference", self.state):
                            raw_output = self.engine.backend_instance.run(batch.batch_tensor)

                        with execution_boundary("OutputSplitting", self.state):
                            split_outputs = self.engine.plugin.split_batch(raw_output, count)

                        with execution_boundary("Postprocessing", self.state):
                            results = []
                            for sample_output in split_outputs:
                                self.state.check_cancelled()
                                results.append(self.engine.postprocess_and_audit(sample_output))

                    except Exception as exc:
                        self.state.check_cancelled()
                        fallback_tensors = (
                            self._extract_sequential_tensors(batch) if self.fallback_to_sequential else None
                        )
                        if fallback_tensors is not None:
                            self.runner._batching_disabled = True
                            batch.batch_tensor = None
                            self.state.warn_once(
                                key="batch_run_fallback",
                                message=f"Batch execution failed for model '{self.engine.model_id}': {exc}. Sequential fallback active.",
                            )
                            results = self.runner._run_sequential(fallback_tensors)
                        else:
                            raise
                else:
                    seq_tensors = self._extract_sequential_tensors(batch)
                    assert seq_tensors is not None
                    batch.batch_tensor = None
                    results = self.runner._run_sequential(seq_tensors)

                chunk_items = [
                    InferenceResultItem(index=indices[i], input_ref=refs[i], result=results[i]) for i in range(count)
                ]
                batch_ms = (time.perf_counter() - batch_t0) * 1000.0
                logger.debug(
                    "Batch completed model_id=%s start=%d count=%d time_ms=%.1f refs=%s",
                    self.engine.model_id,
                    start,
                    count,
                    batch_ms,
                    _fmt_refs(refs),
                )

                yield InferenceResult(total_inputs=total_inputs, items=chunk_items, errors=batch.errors)

        finally:
            stop_event.set()
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            producer.join(timeout=1.0)

            # Restore original PyTorch thread count cleanly
            if orig_threads is not None:
                torch_mod = sys.modules.get("torch")
                if torch_mod is not None:
                    torch_mod.set_num_threads(orig_threads)


# endregion Batch Pipeline


class BatchRunner:
    def __init__(self, engine: InferenceEngine, state: SessionRunnerState, backend: Backend) -> None:
        self.engine = engine
        self.state = state
        self.backend = backend
        self._batching_disabled = False

    def resolve_batch_method(
        self, requested: Literal["auto", "true", "sequential"], batch_size: int
    ) -> Literal["true", "sequential"]:
        # Reset per inference run
        self._batching_disabled = False
        if batch_size <= 1:
            return "sequential"
        supports_true = self._supports_true_batching()
        if requested == "true":
            if not supports_true:
                logger.warning(
                    "Model_id=%s backend=%s does not support true batching; the run may fail if the export is batch-incompatible",
                    self.engine.model_id,
                    self.backend.value,
                )
            return "true"
        if requested == "sequential":
            return "sequential"
        return "true" if supports_true else "sequential"

    def _supports_true_batching(self) -> bool:
        """Query the backend strictly through the RuntimeExecutor protocol."""
        try:
            return bool(self.engine.backend_instance.supports_true_batching())
        except Exception:
            logger.exception("Backend supports_true_batching() failed; using conservative sequential fallback.")
            return False

    def _run_sequential(self, chunk_tensors: list[Any]) -> list[ModelResult]:
        """Process preprocessed tensors one-by-one with cancellation checks and backend cache cleanup."""
        clear_cache = getattr(self.engine.backend_instance, "clear_cache", None)
        if callable(clear_cache):
            try:
                clear_cache()
            except Exception as exc:
                logger.debug("Backend clear_cache() failed during sequential fallback: %s", exc)

        results = []
        for tensor in chunk_tensors:
            self.state.check_cancelled()
            results.append(self.engine.execute_tensor(tensor))
        return results

    def create_pipeline(
        self,
        method: Literal["true", "sequential"],
        fallback_to_sequential: bool,
        request: InferenceRequest | None,
        batch_size: int,
        prefetch_batches: int = 2,
        on_item_error: Literal["raise", "record"] = "raise",
        image_fallback_loader: ImageFallbackLoader | None = None,
    ) -> BatchPipeline:
        return BatchPipeline(
            runner=self,
            method=method,
            fallback_to_sequential=fallback_to_sequential,
            request=request,
            batch_size=batch_size,
            prefetch_batches=prefetch_batches,
            on_item_error=on_item_error,
            image_fallback_loader=image_fallback_loader,
        )
