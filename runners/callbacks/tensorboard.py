import torch
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from tensorboard.program import TensorBoard
from torch.utils.tensorboard import SummaryWriter
from collections.abc import Iterator, Mapping, Sequence
from fnmatch import fnmatchcase
from glob import escape
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .base import BaseCallback
from runners import BaseRunner
from utils import (
    DiscreteHistogram,
    MultilineValues,
    RuntimeContext,
    get_logger,
    scalar_metrics,
    launch_tensorboard
)


logger = get_logger(__name__)

_RUN_PATH_ESCAPES = {codepoint: quote(chr(codepoint), safe="[], ") for codepoint in range(128)}


@dataclass
class _HistogramAccumulator:
    bin_edges: torch.Tensor
    counts: torch.Tensor
    num: torch.Tensor
    total: torch.Tensor
    sum_squares: torch.Tensor
    minimum: torch.Tensor
    maximum: torch.Tensor
    labels: tuple[str, ...] | None = None

    @classmethod
    def create(
        cls,
        values: torch.Tensor,
        bin_edges: Sequence[float],
        *,
        labels: tuple[str, ...] | None = None,
    ) -> "_HistogramAccumulator":

        edges = torch.as_tensor(
            bin_edges,
            dtype=values.dtype,
            device=values.device,
        )
        return cls(
            bin_edges=edges,
            counts=torch.zeros(
                edges.numel() - 1,
                dtype=torch.long,
                device=values.device,
            ),
            num=torch.zeros((), dtype=torch.long, device=values.device),
            total=torch.zeros((), dtype=values.dtype, device=values.device),
            sum_squares=torch.zeros(
                (), dtype=values.dtype, device=values.device
            ),
            minimum=torch.full(
                (), torch.inf, dtype=values.dtype, device=values.device
            ),
            maximum=torch.full(
                (), -torch.inf, dtype=values.dtype, device=values.device
            ),
            labels=labels,
        )

    def update(
        self,
        values: torch.Tensor
    ) -> None:

        flat_values = values.flatten()
        if flat_values.numel() == 0:
            return
        bucket_ids = torch.bucketize(
            flat_values,
            self.bin_edges[1:-1],
        )
        self.counts += torch.bincount(
            bucket_ids,
            minlength=self.counts.numel(),
        )
        self.num += flat_values.numel()
        self.total += flat_values.sum()
        self.sum_squares += torch.square(flat_values).sum()
        self.minimum.copy_(torch.minimum(self.minimum, flat_values.min()))
        self.maximum.copy_(torch.maximum(self.maximum, flat_values.max()))


    def update_discrete(
        self,
        counts: tuple[int, ...],
    ) -> None:

        frequencies = torch.as_tensor(
            counts, dtype=self.counts.dtype, device=self.counts.device,
        )
        occupied = frequencies.nonzero().flatten()
        if not occupied.numel():
            return
        centers = torch.arange(
            frequencies.numel(), dtype=self.total.dtype, device=self.total.device,
        )
        self.counts += frequencies
        self.num += frequencies.sum()
        self.total += (frequencies * centers).sum()
        self.sum_squares += (frequencies * centers.square()).sum()
        self.minimum.copy_(torch.minimum(self.minimum, centers[occupied[0]]))
        self.maximum.copy_(torch.maximum(self.maximum, centers[occupied[-1]]))


@dataclass
class _MultilineAccumulator:
    counts: list[int]
    labels: tuple[str, ...] | None


class TensorboardCallback(BaseCallback):

    _SERVER_URLS: dict[Path, str] = {}
    _MULTILINE_COUNT_REDUCTIONS = frozenset(("multiline_count", "multiline_share"))
    _MULTILINE_REDUCTIONS = _MULTILINE_COUNT_REDUCTIONS | {"multiline_value"}
    _METRIC_REDUCTIONS = frozenset((
        "value",
        "mean", "std", "min", "max",
        "histogram", *_MULTILINE_REDUCTIONS,
    ))

    def __init__(
        self,
        runner: BaseRunner,
        context: RuntimeContext,
        log_dir: str = "tensorboard",
        step_log_interval: int = 1,
        distribution_step_interval: int = 2000,
        flush_secs: int = 10,
        initial_load_timeout: float = 600.0,
        max_reload_threads: int = 4,
        step_metrics: Mapping[str, Sequence[str]] | None = None,
        stage_index: int | None = None,
        *args, **kwargs,
    ) -> None:
        
        if step_log_interval <= 0:
            raise ValueError("'step_log_interval' must be greater than 0.")
        if distribution_step_interval <= 0:
            raise ValueError(
                "'distribution_step_interval' must be greater than 0."
            )
        if (
            not isinstance(flush_secs, int)
            or isinstance(flush_secs, bool)
            or flush_secs <= 0
        ):
            raise ValueError("'flush_secs' must be a positive integer.")
        if not log_dir:
            raise ValueError("'log_dir_name' cannot be empty.")
        if initial_load_timeout <= 0.0:
            raise ValueError("'initial_load_timeout' must be greater than 0.")
        if (
            not isinstance(max_reload_threads, int)
            or isinstance(max_reload_threads, bool)
            or max_reload_threads <= 0
        ):
            raise ValueError("'max_reload_threads' must be a positive integer.")

        self.runner = runner
        self.step_log_interval = step_log_interval
        self.distribution_step_interval = distribution_step_interval
        self.flush_secs = flush_secs
        self.initial_load_timeout = float(initial_load_timeout)
        self.max_reload_threads = max_reload_threads
        self.step_metrics = self._validate_step_metrics(step_metrics)
        self.tensorboard_root_dir = Path(context.save_dir) / log_dir
        self.tensorboard_log_dir = (
            self.tensorboard_root_dir
            if stage_index is None
            else self.tensorboard_root_dir / f"stage_{stage_index:03d}"
        )

        self.writer: SummaryWriter | None = None
        run_name = (
            self.tensorboard_log_dir.name if stage_index is not None
            else Path(context.save_dir).resolve().name
        )
        self._multiline_run_prefix = f"{self._run_path_component(run_name)}_"
        self._multiline_writers: dict[Path, SummaryWriter] = {}
        self._purge_step: int | None = None
        self.global_step = 0
        self.global_iteration = 0
        self._pending_histograms: dict[str, _HistogramAccumulator] = {}
        self._multiline_counts: dict[str, _MultilineAccumulator] = {}
        self._multiline_values: dict[str, MultilineValues] = {}
        self.tensorboard_url: str
        self._server_started = False
        self._closed = False


    def _on_train_start(
        self,
        *args, **kwargs,
    ) -> bool:

        completed_iterations = self.runner.current_iteration + 1
        self.global_iteration = completed_iterations
        self.global_step = self.global_iteration * self.runner.rollout_length
        if completed_iterations > 0:
            self._purge_step = self.global_step + 1
            # Resume each existing series even if no more samples reach that series.
            event_files = self.tensorboard_root_dir.glob(
                f"{escape(self._multiline_run_prefix)}*/events.out.tfevents.*"
            )
            for run_dir in {path.parent for path in event_files}:
                self._ensure_multiline_writer(run_dir).flush()
        self._ensure_writer().flush()

        if not self._server_started:
            if self.tensorboard_root_dir not in self._SERVER_URLS:
                url = launch_tensorboard(
                    self.tensorboard_root_dir,
                    host="0.0.0.0",
                    initial_load_timeout=self.initial_load_timeout,
                    max_reload_threads=self.max_reload_threads,
                    tensorboard_factory=TensorBoard,
                )
                self._SERVER_URLS[self.tensorboard_root_dir] = url
            self.tensorboard_url = self._SERVER_URLS[self.tensorboard_root_dir]
            self._server_started = True

        logger.info("TensorBoard dir: %s", self.tensorboard_log_dir.as_posix())
        logger.info(f"TensorBoard url: {self.tensorboard_url}")
        return True


    def _on_step_end(
        self,
        info: dict[str, Any],
        *args, **kwargs,
    ) -> bool:
        
        self.global_step += 1
        self._log_step_metrics(info)
        return True


    def _on_iteration_end(
        self,
        info: dict[str, Any],
        *args, **kwargs,
    ) -> bool:
        
        self.global_iteration += 1
        writer = self._ensure_writer()
        for name, value in scalar_metrics(info).items():
            writer.add_scalar(name, value, self.global_step)
        return True


    def _on_train_end(
        self,
        *args, **kwargs,
    ) -> bool:
        self._flush_histograms()
        self._ensure_writer().flush()
        for writer in self._multiline_writers.values():
            writer.flush()
        return True


    def _on_close(
        self,
        *args, **kwargs,
    ) -> bool:
        
        if not self._closed:
            self._pending_histograms.clear()
            self._multiline_counts.clear()
            self._multiline_values.clear()
            with ExitStack() as cleanup:
                if self.writer is not None:
                    cleanup.callback(self.writer.close)
                for writer in self._multiline_writers.values():
                    cleanup.callback(writer.close)
                self._multiline_writers.clear()
            self._closed = True
        return True


    def _log_step_metrics(
        self,
        info: Mapping[str, Any],
    ) -> None:

        writer = self._ensure_writer()
        log = self.global_step % self.step_log_interval == 0

        scalar_values = scalar_metrics(info)
        for name, value in info.items():
            
            reductions = self._matching_reductions(name)
            if not reductions:
                continue

            if isinstance(value, MultilineValues):
                if "multiline_value" in reductions:
                    self._multiline_values[name] = value
                continue

            if isinstance(value, DiscreteHistogram):
                if not reductions.isdisjoint(self._MULTILINE_COUNT_REDUCTIONS):
                    self._accumulate_multiline_counts(name, value)
                elif "histogram" in reductions:
                    self._accumulate_discrete_histogram(name, value)
                continue

            reductions.difference_update(self._MULTILINE_REDUCTIONS)
            if not reductions:
                continue

            if name in scalar_values:
                if log and "value" in reductions:
                    writer.add_scalar(
                        name,
                        scalar_values[name],
                        self.global_step,
                    )
                continue

            if not isinstance(value, torch.Tensor):
                continue

            if "value" in reductions:
                raise ValueError(
                    f"Vector metric {name!r} cannot use the 'value' reduction."
                )

            tensor = value.detach().float()
            if log:
                for reduction in reductions - {"histogram"}:
                    # Consume reusable step buffers synchronously. The
                    # reduction returns a Python float, so the writer never
                    # retains a reference to the source tensor.
                    reduced = self._reduce_tensor(tensor, reduction)
                    writer.add_scalar(
                        f"{name}/{reduction}",
                        reduced,
                        self.global_step,
                    )

            if "histogram" in reductions:
                # The accumulator copies counts and scalar statistics into
                # callback-owned tensors instead of retaining ``tensor``.
                self._accumulate_histogram(name, tensor)

        if self.global_step % self.distribution_step_interval == 0:
            self._flush_histograms()
            self._flush_multiline()


    def _accumulate_histogram(
        self,
        name: str,
        tensor: torch.Tensor,
    ) -> None:

        accumulator = self._pending_histograms.get(name)
        if accumulator is None:
            writer = self._ensure_writer()
            accumulator = _HistogramAccumulator.create(
                tensor,
                writer.default_bins,
            )
            self._pending_histograms[name] = accumulator
        accumulator.update(tensor)


    def _flush_histograms(self) -> None:

        writer = self._ensure_writer()
        for name, accumulator in self._pending_histograms.items():
            sample_count = int(accumulator.num.item())
            if sample_count == 0:
                continue
            counts = accumulator.counts.cpu()
            edges = accumulator.bin_edges.cpu()
            nonzero_bins = torch.nonzero(counts, as_tuple=False).flatten()
            first_bin = int(nonzero_bins[0].item())
            last_bin = int(nonzero_bins[-1].item())
            if first_bin > 0:
                bucket_counts = counts[first_bin - 1:last_bin + 1]
                bucket_limits = edges[first_bin:last_bin + 2]
            else:
                bucket_counts = torch.cat((
                    torch.zeros(1, dtype=counts.dtype),
                    counts[:last_bin + 1],
                ))
                bucket_limits = edges[:last_bin + 2]
            writer.add_histogram_raw(
                name,
                min=float(accumulator.minimum.item()),
                max=float(accumulator.maximum.item()),
                num=sample_count,
                sum=float(accumulator.total.item()),
                sum_squares=float(accumulator.sum_squares.item()),
                bucket_limits=bucket_limits.tolist(),
                bucket_counts=bucket_counts.tolist(),
                global_step=self.global_step,
            )
        self._pending_histograms.clear()


    def _accumulate_discrete_histogram(
        self,
        name: str,
        histogram: DiscreteHistogram,
    ) -> None:

        accumulator = self._pending_histograms.get(name)
        if accumulator is None:
            accumulator = _HistogramAccumulator.create(
                torch.empty((), dtype=torch.float64),
                [index - .5 for index in range(len(histogram.counts) + 1)],
                labels=histogram.labels,
            )
            self._pending_histograms[name] = accumulator
        elif (
            accumulator.labels != histogram.labels
            or accumulator.counts.numel() != len(histogram.counts)
        ):
            raise ValueError(
                f"Discrete histogram bins changed while accumulating {name!r}."
            )
        accumulator.update_discrete(histogram.counts)


    def _accumulate_multiline_counts(
        self,
        name: str,
        histogram: DiscreteHistogram,
    ) -> None:

        pending = self._multiline_counts.get(name)
        if pending is None:
            self._multiline_counts[name] = _MultilineAccumulator(
                counts=list(histogram.counts),
                labels=histogram.labels,
            )
            return

        if (
            pending.labels != histogram.labels
            or len(pending.counts) != len(histogram.counts)
        ):
            raise ValueError(
                f"Discrete histogram bins changed for multiline metric {name!r}."
            )

        for index, count in enumerate(histogram.counts):
            pending.counts[index] += count


    def _flush_multiline(self) -> None:
        for name, pending in self._multiline_counts.items():
            self._write_multiline_counts(name, pending.counts, pending.labels)
            for index in range(len(pending.counts)):
                pending.counts[index] = 0
        for name, snapshot in self._multiline_values.items():
            writers = self._multiline_writers_for(name, snapshot.labels)
            for writer, value in zip(
                writers, snapshot.values.detach().tolist(), strict=True,
            ):
                writer.add_scalar(
                    name, value, self.global_step,
                    new_style=True, double_precision=True,
                )


    def _write_multiline_counts(
        self,
        name: str,
        counts: Sequence[int],
        labels: tuple[str, ...] | None,
    ) -> None:

        reductions = self._matching_reductions(name)
        write_count = "multiline_count" in reductions
        write_share = "multiline_share" in reductions
        total_count = sum(counts) if write_share else 0
        if labels is None:
            labels = tuple(str(index) for index in range(len(counts)))
        writers = self._multiline_writers_for(name, labels)
        for writer, count in zip(writers, counts, strict=True):
            if write_count:
                writer.add_scalar(
                    f"{name}/count", count, self.global_step,
                    new_style=True, double_precision=True,
                )
            if write_share:
                share = count / total_count if total_count else 0.
                writer.add_scalar(
                    f"{name}/share", share, self.global_step,
                    new_style=True, double_precision=True,
                )


    def _multiline_writers_for(
        self,
        name: str,
        labels: tuple[str, ...],
    ) -> Iterator[SummaryWriter]:
        metric_name = self._run_path_component(name).replace("%2F", "_")
        duplicate_labels = Counter(label.casefold() for label in labels)
        for index, label in enumerate(labels):
            label_name = self._run_path_component(label)
            if duplicate_labels[label.casefold()] > 1:
                label_name = f"{label_name}@{index}"
            run_name = f"{self._multiline_run_prefix}{metric_name}_{label_name}"
            yield self._ensure_multiline_writer(self.tensorboard_root_dir / run_name)


    @staticmethod
    def _run_path_component(value: str) -> str:
        encoded = value.translate(_RUN_PATH_ESCAPES)
        trimmed = encoded.rstrip(". ")
        suffix = encoded[len(trimmed):].replace(".", "%2E").replace(" ", "%20")
        return trimmed + suffix


    def _ensure_multiline_writer(
        self,
        run_dir: Path,
    ) -> SummaryWriter:
        writer = self._multiline_writers.get(run_dir)
        if writer is None:
            writer = SummaryWriter(
                log_dir=str(run_dir.resolve()),
                # TensorBoard needs an initial START event to recognize a later restart.
                purge_step=self._purge_step if self._purge_step is not None else 0,
                flush_secs=self.flush_secs,
            )
            self._multiline_writers[run_dir] = writer
        return writer


    def _ensure_writer(self) -> SummaryWriter:
        if self.writer is None:
            self.writer = SummaryWriter(
                log_dir=str(self.tensorboard_log_dir.resolve()),
                purge_step=self._purge_step,
                flush_secs=self.flush_secs,
            )
        return self.writer


    def _matching_reductions(
        self,
        name: str
    ) -> set[str]:
        
        matches = {
            reduction
            for pattern, reductions in self.step_metrics.items()
            if fnmatchcase(name, pattern)
            for reduction in reductions
        }
        self._validate_reduction_combination(name, matches)
        return matches


    @staticmethod
    def _reduce_tensor(tensor: torch.Tensor, reduction: str) -> float:
        if reduction == "mean":
            result = tensor.mean()
        elif reduction == "std":
            result = tensor.std(correction=0)
        elif reduction == "min":
            result = tensor.min()
        elif reduction == "max":
            result = tensor.max()
        else:
            raise ValueError(f"Unsupported vector reduction: {reduction!r}.")
        return float(result.item())


    @classmethod
    def _validate_step_metrics(
        cls,
        step_metrics: Mapping[str, Sequence[str]] | None,
    ) -> dict[str, frozenset[str]]:
        
        if step_metrics is None:
            return {}

        validated: dict[str, frozenset[str]] = {}
        for pattern, reductions in step_metrics.items():

            if not isinstance(pattern, str) or not pattern:
                raise ValueError("Step metric patterns must be non-empty strings.")
            if isinstance(reductions, str):
                raise TypeError(
                    f"Step metric reductions for {pattern!r} must be a sequence."
                )
            
            reduction_set = frozenset(reductions)
            unknown = reduction_set - cls._METRIC_REDUCTIONS
            if unknown:
                raise ValueError(
                    f"Unsupported metric reductions for {pattern!r}: "
                    f"{sorted(unknown)}."
                )
            
            cls._validate_reduction_combination(pattern, reduction_set)
            validated[pattern] = reduction_set

        return validated


    @classmethod
    def _validate_reduction_combination(
        cls,
        name: str,
        reductions: set[str] | frozenset[str],
    ) -> None:

        if "value" in reductions and len(reductions) > 1:
            raise ValueError(
                f"Metric {name!r} must use 'value' by itself."
            )

        if (
            "histogram" in reductions
            and not reductions.isdisjoint(cls._MULTILINE_REDUCTIONS)
        ):
            raise ValueError(
                f"Metric {name!r} cannot combine 'histogram' with a multiline reduction."
            )

        if (
            "multiline_value" in reductions
            and not reductions.isdisjoint(cls._MULTILINE_COUNT_REDUCTIONS)
        ):
            raise ValueError(
                f"Metric {name!r} cannot combine 'multiline_value' with count reductions."
            )
