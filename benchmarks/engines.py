"""Engine adapters and cost instrumentation for the benchmark.

Adapters drive an engine exactly like a chat application would: one call per
chat turn, a save at the end of each session, and read-only retrieval for
probes. Embedding and vector-store calls are counted and timed so efficiency is
measured on the same run as quality.

To benchmark a new engine, subclass :class:`EngineAdapter` and register it in
:data:`ENGINES`.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import re
import time
from collections import Counter
from datetime import datetime
from types import SimpleNamespace
from typing import Any

from memhawk import MemHawk
from memhawk.v2 import MemHawkV2
from memhawk.v3 import MemHawkV3


class Meter:
    """Accumulates embedding and vector-store cost counters."""

    def __init__(self) -> None:
        self.embed_requests = 0
        self.embed_inputs = 0
        self.embed_chars = 0
        self.embed_seconds = 0.0
        self.db_calls: Counter[str] = Counter()
        self.db_seconds = 0.0

    def snapshot(self) -> dict[str, Any]:
        return {
            "embed_requests": self.embed_requests,
            "embed_inputs": self.embed_inputs,
            "embed_chars": self.embed_chars,
            "embed_seconds": self.embed_seconds,
            "db_calls": sum(self.db_calls.values()),
            "db_seconds": self.db_seconds,
        }

    def delta(self, before: dict[str, Any]) -> dict[str, Any]:
        now = self.snapshot()
        return {key: now[key] - before[key] for key in now}


class InstrumentedEmbeddings:
    """Wraps an OpenAI-style ``embeddings`` resource and counts every call."""

    def __init__(self, inner: Any, meter: Meter):
        self._inner = inner
        self._meter = meter

    def create(self, model: str, input: Any, **kwargs: Any) -> Any:
        texts = [input] if isinstance(input, str) else list(input)
        started = time.perf_counter()
        response = self._inner.create(model=model, input=input, **kwargs)
        self._meter.embed_seconds += time.perf_counter() - started
        self._meter.embed_requests += 1
        self._meter.embed_inputs += len(texts)
        self._meter.embed_chars += sum(len(text) for text in texts)
        return response


class InstrumentedCollection:
    """Transparent proxy around a Chroma collection that counts method calls."""

    def __init__(self, inner: Any, meter: Meter):
        self._inner = inner
        self._meter = meter

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._inner, name)
        if not callable(attribute):
            return attribute

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            started = time.perf_counter()
            try:
                return attribute(*args, **kwargs)
            finally:
                self._meter.db_seconds += time.perf_counter() - started
                self._meter.db_calls[name] += 1

        return wrapped


class HashingEmbeddings:
    """Deterministic, dependency-free embeddings for smoke tests.

    Quality numbers produced with it say nothing about real retrieval; use it
    to test the harness and to compare cost counters offline.
    """

    def __init__(self, dimensions: int = 384):
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        tokens = re.findall(r"\w+", text.casefold())
        features = tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
        vector = [0.0] * self.dimensions
        for feature in features:
            digest = hashlib.md5(feature.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dimensions
            vector[index] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def create(self, model: str, input: Any, **_: Any) -> Any:
        texts = [input] if isinstance(input, str) else list(input)
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=self._embed(text)) for text in texts]
        )


class EngineAdapter:
    """Drives one engine instance through scenarios."""

    name = "base"
    oracle_keys = False
    description = ""

    def __init__(
        self,
        embeddings: Any,
        collection: Any,
        embed_model: str,
        overrides: dict[str, Any] | None = None,
    ):
        raise NotImplementedError

    def user_message(self, turn: dict[str, Any]) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "user", "content": turn["user"]}
        keys = turn.get("memory_keys") or []
        if self.oracle_keys and keys:
            message["metadata"] = {"memory_key": keys[0]}
        return message

    def set_time(self, now: datetime) -> None:
        """Simulated wall clock for engines that use timestamps."""

    def chat_turn(
        self, turn: dict[str, Any], history: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        raise NotImplementedError

    def end_session(self, history: list[dict[str, Any]]) -> None:
        raise NotImplementedError

    def retrieve(
        self, query: str, history: list[dict[str, Any]], top_k: int | None
    ) -> list[str]:
        raise NotImplementedError

    def configuration(self) -> dict[str, Any]:
        return {}


def _constructor_defaults(cls: type) -> dict[str, Any]:
    return {
        name: parameter.default
        for name, parameter in inspect.signature(cls.__init__).parameters.items()
        if parameter.default is not inspect.Parameter.empty
    }


class V1Adapter(EngineAdapter):
    name = "v1"
    description = "MemHawk (original), README integration pattern"
    _skip = {"api_url", "api_key", "db_path"}

    def __init__(self, embeddings, collection, embed_model, overrides=None):
        defaults = _constructor_defaults(MemHawk)
        config = {k: v for k, v in defaults.items() if k not in self._skip}
        config["embed_model"] = embed_model
        for key, value in (overrides or {}).items():
            if key not in config:
                raise ValueError(f"v1 has no setting {key!r}")
            config[key] = value
        engine = MemHawk.__new__(MemHawk)
        for key, value in config.items():
            setattr(engine, key, value)
        engine.api_client = SimpleNamespace(embeddings=embeddings)
        engine.collection = collection
        self.engine = engine
        self.config = config

    def chat_turn(self, turn, history):
        self.engine.run(turn["user"], history)
        history = history + [
            self.user_message(turn),
            {"role": "assistant", "content": turn["assistant"]},
        ]
        return self.engine.archive_oldest_pair_if_needed(history)

    def end_session(self, history):
        self.engine.save_history(history)

    def retrieve(self, query, history, top_k):
        return self.engine.retrieve_context(query, history=history, top_k=top_k)

    def configuration(self):
        return dict(self.config)


class V2Adapter(EngineAdapter):
    name = "v2"
    description = "MemHawkV2 without memory keys (realistic)"
    engine_cls: type = MemHawkV2
    fixed: dict[str, Any] = {}

    def __init__(self, embeddings, collection, embed_model, overrides=None):
        config = {"embed_model": embed_model, **(overrides or {})}
        defaults = {
            **_constructor_defaults(MemHawkV2),
            **_constructor_defaults(self.engine_cls),
        }
        unknown = set(config) - set(defaults)
        if unknown:
            raise ValueError(f"{self.name} has no setting(s) {sorted(unknown)}")
        self.engine = self.engine_cls(
            api_client=SimpleNamespace(embeddings=embeddings),
            collection=collection,
            namespace="benchmark",
            **self.fixed,
            **config,
        )
        self.config = {**defaults, **self.fixed, **config}
        for key in ("api_client", "collection", "memory_key_resolver", "api_key"):
            self.config.pop(key, None)

    def set_time(self, now):
        self.engine._utc_now = lambda: now

    def chat_turn(self, turn, history):
        _, history = self.engine.run_with_history(turn["user"], history)
        return history + [
            self.user_message(turn),
            {"role": "assistant", "content": turn["assistant"]},
        ]

    def end_session(self, history):
        self.engine.save_history(history)

    def retrieve(self, query, history, top_k):
        return self.engine.retrieve_context(query, history=history, top_k=top_k)

    def configuration(self):
        return dict(self.config)


class V2OracleAdapter(V2Adapter):
    name = "v2-keys"
    oracle_keys = True
    description = "MemHawkV2 with perfect memory keys (upper bound, not realistic)"


class V3Adapter(V2Adapter):
    name = "v3"
    description = "MemHawkV3 hybrid retrieval without memory keys (realistic)"
    engine_cls = MemHawkV3
    fixed = {"lexical_index_path": ":memory:"}


ENGINES: dict[str, type[EngineAdapter]] = {
    adapter.name: adapter
    for adapter in (V1Adapter, V2Adapter, V2OracleAdapter, V3Adapter)
}
