"""Durable SQLite-backed LangGraph `BaseCheckpointSaver` (Layer 6)."""

from __future__ import annotations

import random
import sqlite3
import threading
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    DeltaChannelHistory,
    PendingWrite,
    SerializerProtocol,
    get_checkpoint_id,
    get_checkpoint_metadata,
    writes_sort_key,
)


class SQLiteCheckpointSaver(BaseCheckpointSaver[str]):
    """SQLite checkpoint saver supporting LangGraph pause/resume across restarts."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        lock: threading.RLock,
        *,
        serde: SerializerProtocol | None = None,
    ) -> None:
        super().__init__(serde=serde)
        self._conn = conn
        self._lock = lock

    def _load_blobs(
        self,
        thread_id: str,
        checkpoint_ns: str,
        versions: ChannelVersions,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        with self._lock:
            for ch, ver in versions.items():
                row = self._conn.execute(
                    """
                    SELECT type, blob FROM graph_blobs
                    WHERE thread_id = ? AND checkpoint_ns = ? AND channel = ? AND version = ?
                    """,
                    (thread_id, checkpoint_ns, ch, str(ver)),
                ).fetchone()
                if row is None or row["type"] == "empty":
                    continue
                result[ch] = self.serde.loads_typed((row["type"], bytes(row["blob"])))
        return result

    def _ordered_writes(
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str
    ) -> list[tuple[str, str, tuple[str, bytes], str]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT task_id, idx, channel, type, value_blob, task_path
                FROM graph_writes
                WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                """,
                (thread_id, checkpoint_ns, checkpoint_id),
            ).fetchall()
        items: list[tuple[tuple[str, int], tuple[str, str, tuple[str, bytes], str]]] = [
            (
                (str(r["task_id"]), int(r["idx"])),
                (
                    str(r["task_id"]),
                    str(r["channel"]),
                    (str(r["type"]), bytes(r["value_blob"])),
                    str(r["task_path"]),
                ),
            )
            for r in rows
        ]
        items.sort(key=lambda pair: writes_sort_key(pair[1][3], *pair[0]))
        return [pair[1] for pair in items]

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        requested_cp_id = get_checkpoint_id(config)

        with self._lock:
            if requested_cp_id:
                row = self._conn.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id, type, checkpoint_blob, metadata_blob
                    FROM graph_checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, checkpoint_ns, requested_cp_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id, type, checkpoint_blob, metadata_blob
                    FROM graph_checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ?
                    ORDER BY checkpoint_id DESC
                    LIMIT 1
                    """,
                    (thread_id, checkpoint_ns),
                ).fetchone()

        if row is None:
            return None

        checkpoint_id = str(row["checkpoint_id"])
        parent_id = row["parent_checkpoint_id"]
        checkpoint_data: Checkpoint = self.serde.loads_typed(
            (str(row["type"]), bytes(row["checkpoint_blob"]))
        )
        metadata: CheckpointMetadata = self.serde.loads_typed(
            ("json", bytes(row["metadata_blob"]))
            if row["metadata_blob"][:1] == b"{"
            else self._decode_typed_bytes(bytes(row["metadata_blob"]))
        )
        writes = self._ordered_writes(thread_id, checkpoint_ns, checkpoint_id)

        resolved_config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }
        return CheckpointTuple(
            config=config if requested_cp_id else resolved_config,
            checkpoint={
                **checkpoint_data,
                "channel_values": self._load_blobs(
                    thread_id, checkpoint_ns, checkpoint_data["channel_versions"]
                ),
            },
            metadata=metadata,
            pending_writes=[(tid, ch, self.serde.loads_typed(val)) for tid, ch, val, _ in writes],
            parent_config=(
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": str(parent_id),
                    }
                }
                if parent_id
                else None
            ),
        )

    @staticmethod
    def _encode_typed_bytes(typed: tuple[str, bytes]) -> bytes:
        tag = typed[0].encode("utf-8")
        return len(tag).to_bytes(2, "big") + tag + typed[1]

    @staticmethod
    def _decode_typed_bytes(raw: bytes) -> tuple[str, bytes]:
        tag_len = int.from_bytes(raw[:2], "big")
        tag = raw[2 : 2 + tag_len].decode("utf-8")
        return (tag, raw[2 + tag_len :])

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        params: list[Any] = []
        clauses: list[str] = []
        if config:
            clauses.append("thread_id = ?")
            params.append(str(config["configurable"]["thread_id"]))
            if "checkpoint_ns" in config["configurable"]:
                clauses.append("checkpoint_ns = ?")
                params.append(str(config["configurable"]["checkpoint_ns"]))
            if cp_id := get_checkpoint_id(config):
                clauses.append("checkpoint_id = ?")
                params.append(cp_id)
        if before and (before_id := get_checkpoint_id(before)):
            clauses.append("checkpoint_id < ?")
            params.append(before_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                       type, checkpoint_blob, metadata_blob
                FROM graph_checkpoints
                {where_sql}
                ORDER BY checkpoint_id DESC
                """,
                params,
            ).fetchall()

        remaining = limit
        for row in rows:
            metadata: CheckpointMetadata = self.serde.loads_typed(
                self._decode_typed_bytes(bytes(row["metadata_blob"]))
            )
            if filter and not all(metadata.get(k) == v for k, v in filter.items()):
                continue
            if remaining is not None:
                if remaining <= 0:
                    break
                remaining -= 1

            thread_id = str(row["thread_id"])
            checkpoint_ns = str(row["checkpoint_ns"])
            checkpoint_id = str(row["checkpoint_id"])
            parent_id = row["parent_checkpoint_id"]
            checkpoint_data: Checkpoint = self.serde.loads_typed(
                (str(row["type"]), bytes(row["checkpoint_blob"]))
            )
            writes = self._ordered_writes(thread_id, checkpoint_ns, checkpoint_id)
            yield CheckpointTuple(
                config={
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": checkpoint_id,
                    }
                },
                checkpoint={
                    **checkpoint_data,
                    "channel_values": self._load_blobs(
                        thread_id, checkpoint_ns, checkpoint_data["channel_versions"]
                    ),
                },
                metadata=metadata,
                parent_config=(
                    {
                        "configurable": {
                            "thread_id": thread_id,
                            "checkpoint_ns": checkpoint_ns,
                            "checkpoint_id": str(parent_id),
                        }
                    }
                    if parent_id
                    else None
                ),
                pending_writes=[
                    (tid, ch, self.serde.loads_typed(val)) for tid, ch, val, _ in writes
                ],
            )

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        c = checkpoint.copy()
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        parent_id = config["configurable"].get("checkpoint_id")
        values: dict[str, Any] = c.pop("channel_values")  # type: ignore[misc]

        cp_type, cp_bytes = self.serde.dumps_typed(c)
        meta_bytes = self._encode_typed_bytes(
            self.serde.dumps_typed(get_checkpoint_metadata(config, metadata))
        )
        now = datetime.now(UTC).isoformat()

        with self._lock, self._conn:
            for ch, ver in new_versions.items():
                b_type, b_bytes = (
                    self.serde.dumps_typed(values[ch]) if ch in values else ("empty", b"")
                )
                self._conn.execute(
                    """
                    INSERT INTO graph_blobs (thread_id, checkpoint_ns, channel, version, type, blob)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(thread_id, checkpoint_ns, channel, version) DO UPDATE SET
                        type = excluded.type,
                        blob = excluded.blob
                    """,
                    (thread_id, checkpoint_ns, ch, str(ver), b_type, b_bytes),
                )

            self._conn.execute(
                """
                INSERT INTO graph_checkpoints (
                    thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                    type, checkpoint_blob, metadata_blob, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id, checkpoint_ns, checkpoint_id) DO UPDATE SET
                    parent_checkpoint_id = excluded.parent_checkpoint_id,
                    type = excluded.type,
                    checkpoint_blob = excluded.checkpoint_blob,
                    metadata_blob = excluded.metadata_blob
                """,
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint["id"],
                    parent_id,
                    cp_type,
                    cp_bytes,
                    meta_bytes,
                    now,
                ),
            )

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(config["configurable"]["checkpoint_id"])

        with self._lock, self._conn:
            for idx, (channel, val) in enumerate(writes):
                write_idx = WRITES_IDX_MAP.get(channel, idx)
                if write_idx >= 0:
                    existing = self._conn.execute(
                        """
                        SELECT 1 FROM graph_writes
                        WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                          AND task_id = ? AND idx = ?
                        """,
                        (thread_id, checkpoint_ns, checkpoint_id, task_id, write_idx),
                    ).fetchone()
                    if existing is not None:
                        continue
                w_type, w_bytes = self.serde.dumps_typed(val)
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO graph_writes (
                        thread_id, checkpoint_ns, checkpoint_id, task_id, idx,
                        channel, type, value_blob, task_path
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint_id,
                        task_id,
                        write_idx,
                        channel,
                        w_type,
                        w_bytes,
                        task_path,
                    ),
                )

    def delete_thread(self, thread_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM graph_writes WHERE thread_id = ?", (thread_id,))
            self._conn.execute("DELETE FROM graph_blobs WHERE thread_id = ?", (thread_id,))
            self._conn.execute("DELETE FROM graph_checkpoints WHERE thread_id = ?", (thread_id,))

    def get_delta_channel_history(
        self, *, config: RunnableConfig, channels: Sequence[str]
    ) -> Mapping[str, DeltaChannelHistory]:
        if not channels:
            return {}
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        requested_cp = get_checkpoint_id(config)
        with self._lock:
            if not requested_cp:
                top = self._conn.execute(
                    """
                    SELECT checkpoint_id FROM graph_checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ?
                    ORDER BY checkpoint_id DESC LIMIT 1
                    """,
                    (thread_id, checkpoint_ns),
                ).fetchone()
                requested_cp = str(top["checkpoint_id"]) if top else ""

            chain: list[str] = []
            cur_row = (
                self._conn.execute(
                    """
                    SELECT parent_checkpoint_id FROM graph_checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, checkpoint_ns, requested_cp),
                ).fetchone()
                if requested_cp
                else None
            )
            current = (
                str(cur_row["parent_checkpoint_id"])
                if (cur_row and cur_row["parent_checkpoint_id"])
                else None
            )
            while current is not None:
                parent_row = self._conn.execute(
                    """
                    SELECT parent_checkpoint_id FROM graph_checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, checkpoint_ns, current),
                ).fetchone()
                if parent_row is None:
                    break
                chain.append(current)
                current = (
                    str(parent_row["parent_checkpoint_id"])
                    if parent_row["parent_checkpoint_id"]
                    else None
                )

        collected_by_ch: dict[str, list[PendingWrite]] = {c: [] for c in channels}
        seed_by_ch: dict[str, Any] = {}
        remaining = set(channels)

        for cp_id in chain:
            if not remaining:
                break
            with self._lock:
                row = self._conn.execute(
                    """
                    SELECT type, checkpoint_blob FROM graph_checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, checkpoint_ns, cp_id),
                ).fetchone()
            ckpt = (
                self.serde.loads_typed((str(row["type"]), bytes(row["checkpoint_blob"])))
                if row is not None
                else None
            )
            terminated_here: set[str] = set()
            blob_vals: dict[str, Any] = {}
            if ckpt is not None:
                versions = ckpt.get("channel_versions", {})
                for ch in remaining:
                    ver = versions.get(ch)
                    if ver is None:
                        continue
                    with self._lock:
                        brow = self._conn.execute(
                            """
                            SELECT type, blob FROM graph_blobs
                            WHERE thread_id = ? AND checkpoint_ns = ?
                              AND channel = ? AND version = ?
                            """,
                            (thread_id, checkpoint_ns, ch, str(ver)),
                        ).fetchone()
                    if brow is None or brow["type"] == "empty":
                        continue
                    blob_vals[ch] = self.serde.loads_typed((str(brow["type"]), bytes(brow["blob"])))
                    terminated_here.add(ch)

            for tid, ch, serialized, _ in reversed(
                self._ordered_writes(thread_id, checkpoint_ns, cp_id)
            ):
                if ch in remaining:
                    collected_by_ch[ch].append((tid, ch, self.serde.loads_typed(serialized)))

            for ch in terminated_here:
                seed_by_ch[ch] = blob_vals[ch]
                remaining.discard(ch)

        result: dict[str, DeltaChannelHistory] = {}
        for ch in channels:
            entry: DeltaChannelHistory = {"writes": list(reversed(collected_by_ch[ch]))}
            if ch in seed_by_ch:
                entry["seed"] = seed_by_ch[ch]
            result[ch] = entry
        return result

    async def aget_delta_channel_history(
        self, *, config: RunnableConfig, channels: Sequence[str]
    ) -> Mapping[str, DeltaChannelHistory]:
        return self.get_delta_channel_history(config=config, channels=channels)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self.get_tuple(config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        for item in self.list(config, filter=filter, before=before, limit=limit):
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self.put(config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self.put_writes(config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        self.delete_thread(thread_id)

    def get_next_version(self, current: str | None, channel: None) -> str:
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(current.split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"
