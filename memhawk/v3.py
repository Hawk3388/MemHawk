"""Experimental MemHawk V3: hybrid retrieval without vector blending.

V3 keeps the storage model of :class:`memhawk.v2.MemHawkV2` (namespaces,
versions, validity windows, deduplication) and replaces retrieval:

* No averaged query vector. The prompt and a short textual context (recent
  messages + prompt) are embedded as two separate queries in one request.
* Hybrid candidates: dense neighbours for both queries plus BM25 matches from a
  local SQLite FTS5 index (standard library, no extra dependency).
* Weighted reciprocal rank fusion orders the candidates.
* A cosine gate with an absolute and a relative threshold rejects unrelated
  memories and keeps the injected context small.
* Temporal collapse: near-identical memories that share the same rare query
  terms (for example a project name) are treated as versions of one fact and
  only the newest one is kept, also when no ``memory_key`` is available.

Retrieval still needs one embedding request and no LLM call.
"""

from __future__ import annotations

import math
import os
import re
import sqlite3
import time
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

from .v2 import MemHawkV2, MemoryCandidate

_TOKEN = re.compile(r"\w+", re.UNICODE)
STOPWORDS = frozenset(
    """
    a an and are as at be but by can could did do does for from had has have how
    i if in into is it its me my of on or our please so than that the their them
    then there these they this to up us was we were what when where which who whom
    why will with would you your again also just now about any some one two
    der die das ein eine einen einem einer und oder ist sind war wir ihr ich du er
    sie es mit von zu im in am an auf aus bei für fur nach nicht noch nochmal wie
    was wer wann wo welche welcher welches welchen unser unsere unseren mein meine
    meinen dein deine hat haben habe den dem des als auch aber ob dass da so
    """.split()
)


def tokenize(text: str) -> list[str]:
    return [
        token
        for token in _TOKEN.findall(text.casefold())
        if len(token) > 1 and token not in STOPWORDS
    ]


def value_tokens(text: str) -> set[str]:
    """Tokens that look like values: numbers or mid-sentence capitalised names."""
    values = set()
    for match in _TOKEN.finditer(text):
        token = match.group()
        before = text[: match.start()].rstrip()
        sentence_start = not before or before[-1] in ".?!:\n\"'"
        if any(char.isdigit() for char in token) or (
            len(token) > 1 and token[0].isupper() and not sentence_start
        ):
            values.add(token.casefold())
    return values


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _cosine_distance(left: list[float], right: list[float]) -> float:
    return 1.0 - sum(a * b for a, b in zip(left, right))


class LexicalIndex:
    """Minimal BM25 index on SQLite FTS5, keyed by memory ID and namespace."""

    def __init__(self, path: str):
        self.connection = sqlite3.connect(path, check_same_thread=False)
        self.connection.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS memories USING fts5("
            "memory_id UNINDEXED, namespace UNINDEXED, content, "
            "tokenize='unicode61 remove_diacritics 2')"
        )
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS indexed ("
            "memory_id TEXT PRIMARY KEY, namespace TEXT NOT NULL)"
        )
        self.connection.commit()

    def add(self, memory_id: str, namespace: str, text: str) -> None:
        cursor = self.connection.execute(
            "INSERT OR IGNORE INTO indexed (memory_id, namespace) VALUES (?, ?)",
            (memory_id, namespace),
        )
        if cursor.rowcount:
            self.connection.execute(
                "INSERT INTO memories (memory_id, namespace, content) VALUES (?, ?, ?)",
                (memory_id, namespace, text),
            )
        self.connection.commit()

    def count(self, namespace: str) -> int:
        return self.connection.execute(
            "SELECT COUNT(*) FROM indexed WHERE namespace = ?", (namespace,)
        ).fetchone()[0]

    def search(self, namespace: str, tokens: list[str], limit: int) -> list[str]:
        if not tokens or limit <= 0:
            return []
        query = " OR ".join(f'"{token}"' for token in dict.fromkeys(tokens))
        rows = self.connection.execute(
            "SELECT memory_id FROM memories WHERE memories MATCH ? AND namespace = ? "
            "ORDER BY bm25(memories) LIMIT ?",
            (query, namespace, limit),
        ).fetchall()
        return [row[0] for row in rows]

    def document_frequency(self, namespace: str, token: str) -> int:
        return self.connection.execute(
            "SELECT COUNT(*) FROM memories WHERE memories MATCH ? AND namespace = ?",
            (f'"{token}"', namespace),
        ).fetchone()[0]


class MemHawkV3(MemHawkV2):
    """Hybrid, version-aware MemHawk variant. See the module docstring."""

    def __init__(
        self,
        *args: Any,
        collection_name: str = "memory_v3",
        retrieval_per_query_k: int = 12,
        max_cosine_distance: float | None = 0.32,
        relative_margin: float | None = 0.08,
        context_messages: int = 2,
        context_discount: float = 0.03,
        channel_weights: tuple[float, float, float] = (1.0, 0.6, 0.6),
        rrf_k: float = 20.0,
        lexical_index_path: str | None = "auto",
        collapse_distance: float | None = 0.3,
        anchor_max_df_ratio: float = 0.08,
        query_prompt: str | None = None,
        document_prompt: str | None = None,
        **kwargs: Any,
    ):
        kwargs.setdefault("max_retrieval_distance", None)
        super().__init__(
            *args,
            collection_name=collection_name,
            retrieval_per_query_k=retrieval_per_query_k,
            **kwargs,
        )
        if context_messages < 0:
            raise ValueError("context_messages must not be negative")
        if len(channel_weights) != 3 or any(w < 0 for w in channel_weights):
            raise ValueError("channel_weights needs three non-negative weights")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than zero")
        self.max_cosine_distance = max_cosine_distance
        self.relative_margin = relative_margin
        self.context_messages = context_messages
        self.context_discount = context_discount
        self.channel_weights = tuple(channel_weights)
        self.rrf_k = rrf_k
        self.collapse_distance = collapse_distance
        self.anchor_max_df_ratio = anchor_max_df_ratio
        default_query, default_document = self.default_prompts(self.embed_model)
        self.query_prompt = default_query if query_prompt is None else query_prompt
        self.document_prompt = (
            default_document if document_prompt is None else document_prompt
        )
        self._fresh_hashes: set[str] = set()
        self.last_pool: dict[str, dict[str, Any]] = {}

        if lexical_index_path == "auto":
            lexical_index_path = os.path.join(self.db_path, "memhawk_v3_lexical.sqlite")
            os.makedirs(self.db_path, exist_ok=True)
        self.lexical: LexicalIndex | None = None
        if lexical_index_path is not None:
            try:
                self.lexical = LexicalIndex(lexical_index_path)
            except sqlite3.OperationalError:  # SQLite built without FTS5
                self.lexical = None
            else:
                self._sync_lexical_index()

    @staticmethod
    def default_prompts(embed_model: str) -> tuple[str, str]:
        """Asymmetric task prompts for models trained with them."""
        if "embeddinggemma" in embed_model.casefold():
            return "task: search result | query: {text}", "title: none | text: {text}"
        return "", ""

    # -- embedding helpers --------------------------------------------------
    def _embed(self, texts: list[str], prompt: str) -> list[list[float]]:
        inputs = [prompt.format(text=text) if prompt else text for text in texts]
        response = self.api_client.embeddings.create(
            model=self.embed_model, input=inputs
        )
        return [item.embedding for item in response.data]

    # -- storage ------------------------------------------------------------
    def _sync_lexical_index(self) -> None:
        if self.lexical is None or self.collection.count() == 0:
            return
        stored = self.collection.get(
            where={"namespace": self.namespace}, include=["documents"]
        )
        ids = stored.get("ids") or []
        if self.lexical.count(self.namespace) >= len(ids):
            return
        for memory_id, document in zip(ids, stored.get("documents") or []):
            if document:
                self.lexical.add(memory_id, self.namespace, document)

    def _find_duplicate_id(self, collection: Any, content_hash: str) -> str | None:
        # Hashes already checked during this archive pass need no second query.
        if content_hash in self._fresh_hashes:
            self._fresh_hashes.discard(content_hash)
            return None
        return super()._find_duplicate_id(collection, content_hash)

    def _store_memory(self, document, embedding, memory_key, metadata, collection):
        # A monotonic insertion stamp orders versions stored within one second.
        metadata = {**(metadata or {}), "stored_ns": time.time_ns()}
        memory_id = super()._store_memory(
            document, embedding, memory_key, metadata, collection
        )
        if self.lexical is not None and collection is self.collection:
            self.lexical.add(memory_id, self.namespace, document)
        return memory_id

    def remember(self, document, memory_key=None, metadata=None, collection=None):
        collection = collection or self.collection
        if not document.strip():
            raise ValueError("document must not be empty")
        if memory_key is not None:
            memory_key = memory_key.strip()
            if not memory_key:
                raise ValueError("memory_key must not be empty")
        content_hash = self._content_hash(document)
        duplicate_id = super()._find_duplicate_id(collection, content_hash)
        if duplicate_id is not None:
            return duplicate_id
        self._fresh_hashes.add(content_hash)
        embedding = self._embed([document], self.document_prompt)[0]
        return self._store_memory(document, embedding, memory_key, metadata, collection)

    def archive_oldest_pair_if_needed(self, history, collection=None, save=False):
        collection = collection or self.collection
        remaining = list(history)
        limit = 0 if save else self.max_live_user_turns
        pending: list[dict[str, Any]] = []
        seen_hashes: set[str] = set()
        while self.count_user_turns(remaining) > limit:
            pair, remaining = self.extract_oldest_turn_pair(remaining)
            if not pair:
                break
            document = self.format_pair_for_embedding(pair)
            content_hash = self._content_hash(document)
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)
            if super()._find_duplicate_id(collection, content_hash) is None:
                pending.append(
                    {
                        "document": document,
                        "hash": content_hash,
                        "memory_key": self.resolve_memory_key(pair),
                        "metadata": self._pair_metadata(pair),
                    }
                )
        if pending:
            embeddings = self._embed(
                [item["document"] for item in pending], self.document_prompt
            )
            for item, embedding in zip(pending, embeddings):
                self._fresh_hashes.add(item["hash"])
                self._store_memory(
                    item["document"], embedding, item["memory_key"],
                    item["metadata"], collection,
                )
        return remaining

    # -- retrieval ----------------------------------------------------------
    def _context_text(self, prompt: str, history: list[dict[str, Any]] | None) -> str | None:
        if not history or self.context_messages == 0:
            return None
        recent = [
            message.get("content", "")
            for message in history[-self.context_messages:]
            if message.get("content")
        ]
        if not recent:
            return None
        return "\n".join([*recent, prompt])

    @staticmethod
    def _split_questions(prompt: str, limit: int = 3) -> list[str]:
        parts = [
            part.strip()
            for part in re.split(r"(?<=[?!.])\s+", prompt)
            if len(tokenize(part)) >= 2
        ]
        return parts[:limit] if len(parts) > 1 else []

    def retrieve_candidates(self, prompt, history=None, collection=None, top_k=None):
        collection = collection or self.collection
        top_k = self.top_k_retrieval if top_k is None else top_k
        if top_k <= 0:
            return []
        total = collection.count()
        if total == 0:
            return []

        context = self._context_text(prompt, history)
        # Channels: (text, RRF weight, distance discount). Prompts with several
        # questions get one extra channel per question so each topic can pass
        # the relative gate on its own.
        prompt_weight, context_weight, lexical_weight = self.channel_weights
        channels = [(prompt, prompt_weight, 0.0)]
        if context is not None:
            channels.append((context, context_weight, self.context_discount))
        independent_from = len(channels)
        channels += [(part, prompt_weight, 0.0) for part in self._split_questions(prompt)]
        vectors = [
            _normalize(v)
            for v in self._embed([text for text, _, _ in channels], self.query_prompt)
        ]

        n_results = min(self.retrieval_per_query_k, total)
        result = collection.query(
            query_embeddings=vectors,
            n_results=n_results,
            where=self._active_where(),
            include=["documents", "metadatas", "embeddings"],
        )
        pool: dict[str, dict[str, Any]] = {}
        for column in range(len(vectors)):
            ids = result.get("ids", [[]])[column]
            documents = result.get("documents", [[]])[column]
            metadatas = result.get("metadatas", [[]])[column]
            embeddings = result.get("embeddings", [[]])[column]
            for memory_id, document, metadata, embedding in zip(
                ids, documents, metadatas, embeddings
            ):
                if document and memory_id not in pool:
                    pool[memory_id] = {
                        "document": document,
                        "metadata": metadata or {},
                        "embedding": _normalize(list(embedding)),
                    }

        lexical_ranks: dict[str, int] = {}
        if self.lexical is not None and collection is self.collection:
            lexical_tokens = tokenize(prompt)
            lexical_ids = self.lexical.search(
                self.namespace, lexical_tokens, self.retrieval_per_query_k
            )
            lexical_ranks = {memory_id: rank for rank, memory_id in enumerate(lexical_ids)}
            missing = [memory_id for memory_id in lexical_ids if memory_id not in pool]
            if missing:
                extra = collection.get(
                    ids=missing,
                    where=self._active_where(),
                    include=["documents", "metadatas", "embeddings"],
                )
                for memory_id, document, metadata, embedding in zip(
                    extra.get("ids") or [],
                    extra.get("documents") or [],
                    extra.get("metadatas") or [],
                    extra.get("embeddings") if extra.get("embeddings") is not None else [],
                ):
                    if document:
                        pool[memory_id] = {
                            "document": document,
                            "metadata": metadata or {},
                            "embedding": _normalize(list(embedding)),
                        }
        if not pool:
            return []

        # Distances of every pooled memory to every query channel.
        for item in pool.values():
            item["distances"] = [
                _cosine_distance(vector, item["embedding"]) + discount
                for vector, (_, _, discount) in zip(vectors, channels)
            ]
            item["gate"] = min(item["distances"])
        # Prompt and context share the global best as reference; each separate
        # question of a multi-question prompt is judged against its own best.
        global_best = min(item["gate"] for item in pool.values())
        best_per_channel = [
            min(item["distances"][channel] for item in pool.values())
            if channel >= independent_from
            else global_best
            for channel in range(len(channels))
        ]

        fused: dict[str, float] = {memory_id: 0.0 for memory_id in pool}
        for channel, (_, weight, _) in enumerate(channels):
            ordered = sorted(pool, key=lambda mid: pool[mid]["distances"][channel])
            for rank, memory_id in enumerate(ordered):
                fused[memory_id] += weight / (self.rrf_k + rank + 1)
        for memory_id, rank in lexical_ranks.items():
            if memory_id in fused:
                fused[memory_id] += lexical_weight / (self.rrf_k + rank + 1)

        self.last_pool = pool  # inspection hook for diagnostics and tests
        accepted = []
        for memory_id, item in pool.items():
            if not any(
                (self.max_cosine_distance is None or distance <= self.max_cosine_distance)
                and (
                    self.relative_margin is None
                    or distance <= best_per_channel[channel] + self.relative_margin
                )
                for channel, distance in enumerate(item["distances"])
            ):
                continue
            candidate = self._candidate_from_result(
                memory_id, item["document"], item["gate"], item["metadata"]
            )
            accepted.append(replace(candidate, ranking_score=-fused[memory_id]))

        selected = self.select_valid_candidates(accepted)
        selected = self._collapse_versions(selected, pool, prompt, context, total)
        return selected[:top_k]

    def _collapse_versions(
        self,
        candidates: list[MemoryCandidate],
        pool: dict[str, dict[str, Any]],
        prompt: str,
        context: str | None,
        total: int,
    ) -> list[MemoryCandidate]:
        """Keep only the newest of near-identical memories about the same anchor."""
        if self.collapse_distance is None or self.lexical is None or len(candidates) < 2:
            return candidates
        query_tokens = set(tokenize(context or prompt))
        max_df = max(2, math.ceil(self.anchor_max_df_ratio * total))
        frequencies = {}
        for token in query_tokens:
            frequency = self.lexical.document_frequency(self.namespace, token)
            if 0 < frequency <= max_df:
                frequencies[token] = frequency
        anchors = set(frequencies)
        if not anchors:
            return candidates

        token_sets = {c.id: set(tokenize(c.document)) for c in candidates}
        frequency_cache: dict[str, int] = {}

        def is_rare(token: str) -> bool:
            if token not in frequency_cache:
                frequency_cache[token] = self.lexical.document_frequency(
                    self.namespace, token
                )
            return frequency_cache[token] <= max_df

        def adds_information(newer: MemoryCandidate, older: MemoryCandidate) -> bool:
            # A new version must introduce a rare value-like term (a new date,
            # name or number); small talk about the same subject does not
            # replace a fact.
            novel = (
                value_tokens(newer.document) - token_sets[older.id] - query_tokens
            )
            return any(is_rare(token) for token in novel)

        kept: list[MemoryCandidate] = []
        oldest = datetime.min.replace(tzinfo=timezone.utc)

        def age_key(candidate: MemoryCandidate) -> tuple[datetime, int]:
            return (
                candidate.created_at or oldest,
                int(candidate.metadata.get("stored_ns", 0)),
            )

        def same_subject(first: set[str], second: set[str]) -> bool:
            # The rarest query terms mentioned by either memory must appear in
            # both; "Aster" vs "Astra" differ there, old and new "Aster" do not.
            union = first | second
            if not union:
                return False
            rarest = min(frequencies[token] for token in union)
            core = {token for token in union if frequencies[token] == rarest}
            return core <= first and core <= second

        for candidate in candidates:
            own_anchors = anchors & token_sets[candidate.id]
            conflict_index = None
            if own_anchors:
                for index, other in enumerate(kept):
                    if not same_subject(own_anchors, anchors & token_sets[other.id]):
                        continue
                    distance = _cosine_distance(
                        pool[candidate.id]["embedding"], pool[other.id]["embedding"]
                    )
                    if distance <= self.collapse_distance:
                        conflict_index = index
                        break
            if conflict_index is None:
                kept.append(candidate)
                continue
            other = kept[conflict_index]
            newer, older = (
                (candidate, other)
                if age_key(candidate) > age_key(other)
                else (other, candidate)
            )
            if not adds_information(newer, older):
                kept.append(candidate)
            else:
                kept[conflict_index] = newer
        return kept
