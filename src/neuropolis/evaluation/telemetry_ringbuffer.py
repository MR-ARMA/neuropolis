"""
Bounded Telemetry Ring-Buffer Writer (`telemetry_ringbuffer`).

Closes `BUG-13`: streams `AgentTurnRecord` and `TickMacroSummary` rows out to disk in
bounded chunks (`JSONL` or optional `Parquet` when `pyarrow` is installed), preventing
unbounded RAM accumulation and heavy deepcopy overhead across long multi-seed runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence

from neuropolis.core.contracts import AgentTurnRecord
from neuropolis.core.registry import PluginNamespace, register_plugin


@register_plugin(PluginNamespace.TELEMETRY, "telemetry_ringbuffer")
class TelemetryRingBufferWriter:
    """Bounded chunked telemetry writer implementing `ITelemetryWriter`."""

    plugin_name: str = "telemetry_ringbuffer"
    plugin_version: str = "3.0.0"

    def __init__(
        self,
        output_dir: Optional[str] = None,
        run_prefix: str = "telemetry",
        format: Literal["jsonl", "parquet"] = "jsonl",
        buffer_flush_size: int = 128,
        **params: Any,
    ) -> None:
        self.output_dir: Optional[Path] = Path(output_dir) if output_dir else None
        self.run_prefix: str = str(run_prefix)
        self.format: Literal["jsonl", "parquet"] = format
        self.buffer_flush_size: int = max(1, int(buffer_flush_size))
        self.extra_params: Dict[str, Any] = dict(params)

        self._turn_buffer: List[Dict[str, Any]] = []
        self._tick_buffer: List[Dict[str, Any]] = []
        self._flushed_turn_count: int = 0
        self._flushed_tick_count: int = 0
        self._parquet_chunk_idx: int = 0
        self._closed: bool = False

        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def turns_path(self) -> Optional[Path]:
        if self.output_dir is None:
            return None
        ext = "parquet" if self.format == "parquet" else "jsonl"
        return self.output_dir / f"{self.run_prefix}_turns.{ext}"

    @property
    def ticks_path(self) -> Optional[Path]:
        if self.output_dir is None:
            return None
        return self.output_dir / f"{self.run_prefix}_ticks.jsonl"

    def write_turn_records(self, records: Sequence[AgentTurnRecord]) -> None:
        if self._closed or not records:
            return
        for rec in records:
            self._turn_buffer.append(rec.model_dump(mode="json"))
        if len(self._turn_buffer) >= self.buffer_flush_size:
            self._flush_turns()

    def write_tick_summary(self, summary: Dict[str, Any]) -> None:
        if self._closed:
            return
        self._tick_buffer.append(dict(summary))
        if len(self._tick_buffer) >= max(4, self.buffer_flush_size // 4):
            self._flush_ticks()

    def _flush_turns(self) -> None:
        if not self._turn_buffer:
            return
        n = len(self._turn_buffer)
        if self.output_dir is not None:
            if self.format == "parquet":
                self._write_parquet_chunk(self._turn_buffer)
            else:
                out_path = self.turns_path
                assert out_path is not None
                with open(out_path, "a", encoding="utf-8") as fh:
                    for row in self._turn_buffer:
                        fh.write(json.dumps(row, allow_nan=False) + "\n")
        self._flushed_turn_count += n
        self._turn_buffer.clear()

    def _write_parquet_chunk(self, rows: List[Dict[str, Any]]) -> None:
        assert self.output_dir is not None
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            flat_rows = [
                {
                    "run_id": r["run_id"],
                    "economy_seed": int(r["economy_seed"]),
                    "tick": int(r["tick"]),
                    "subwave_index": int(r.get("subwave_index", 0)),
                    "agent_id": r["agent_id"],
                    "factorial_cell_id": r["factorial_cell_id"],
                    "json_valid": bool(r["json_valid"]),
                    "abstain": bool(r["abstain"]),
                    "cot_tokens_generated": int(r["cot_tokens_generated"]),
                    "execution_status": str(r["execution_status"]),
                    "payload_json": json.dumps(r, allow_nan=False),
                }
                for r in rows
            ]
            table = pa.Table.from_pylist(flat_rows)
            chunk_path = (
                self.output_dir
                / f"{self.run_prefix}_turns_part{self._parquet_chunk_idx:04d}.parquet"
            )
            pq.write_table(table, str(chunk_path))
            self._parquet_chunk_idx += 1
        except Exception:
            # Graceful fallback to JSONL if optional pyarrow is unavailable
            fallback_path = self.output_dir / f"{self.run_prefix}_turns.jsonl"
            with open(fallback_path, "a", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row, allow_nan=False) + "\n")

    def _flush_ticks(self) -> None:
        if not self._tick_buffer:
            return
        n = len(self._tick_buffer)
        if self.output_dir is not None:
            out_path = self.ticks_path
            assert out_path is not None
            with open(out_path, "a", encoding="utf-8") as fh:
                for row in self._tick_buffer:
                    fh.write(json.dumps(row, allow_nan=False) + "\n")
        self._flushed_tick_count += n
        self._tick_buffer.clear()

    def flush(self) -> None:
        self._flush_turns()
        self._flush_ticks()

    def close(self) -> None:
        if not self._closed:
            self.flush()
            self._closed = True

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "format": self.format,
            "buffer_flush_size": self.buffer_flush_size,
            "flushed_turn_count": self._flushed_turn_count,
            "flushed_tick_count": self._flushed_tick_count,
        }
