# MemHawk

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyPI](https://img.shields.io/pypi/v/memhawk.svg)](https://pypi.org/project/memhawk/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENCE)

**Persistent, retrieval-augmented memory for Python chat applications.**

MemHawk moves older chat turns into a local ChromaDB vector store and retrieves
only the memories that are relevant to the current request. This keeps the live
context compact while preserving useful information across longer conversations
and application restarts.

MemHawk is model-agnostic: it creates an OpenAI-compatible message list but does
not perform the final chat completion itself. Embeddings are generated through an
OpenAI-compatible API, which makes the library suitable for local servers such as
Ollama as well as other compatible providers.

## Features

- Persistent long-term memory backed by ChromaDB
- Automatic archival of complete user/assistant exchanges
- Prompt-first semantic retrieval with recency-weighted history
- Configurable retrieval depth, distance threshold, and live context size
- OpenAI-compatible embedding API
- OpenAI-style output messages for easy integration with existing chat clients
- Optional custom ChromaDB collections
- Local-first defaults with no hosted service required

## How it works

For every new request, MemHawk follows this pipeline:

1. Older completed exchanges are embedded and stored when the configured live
   history limit is exceeded.
2. The current prompt and live history are embedded separately.
3. A prompt-first retrieval vector is created. By default, the current prompt
   contributes 80% and the complete history shares the remaining 20%.
4. ChromaDB returns the nearest stored exchanges.
5. Results above the configured distance threshold are discarded.
6. Relevant memories are added as a system message before the live conversation.

Newer history messages receive more of the history budget than older messages.
The blended vector is also rescaled to preserve the expected embedding magnitude,
which avoids artificially worsening L2 distances through vector averaging.

## Requirements

- Python 3.10 or newer
- An OpenAI-compatible embeddings endpoint
- An embedding model available through that endpoint

The default configuration expects an API at `http://localhost:11434/v1` and an
embedding model named `embeddinggemma-2`.

## Installation

Install the latest release from PyPI:

```bash
python -m pip install memhawk
```

Using a dedicated Conda environment:

```bash
conda create -n memhawk python=3.10
conda activate memhawk
python -m pip install memhawk
```

To work on MemHawk itself, clone the repository and install it in editable mode:

```bash
git clone https://github.com/Hawk3388/MemHawk.git
cd MemHawk
python -m pip install -e .
```

The release currently pins these core dependencies:

- `chromadb==1.5.9`
- `openai==3.1.0`

## Quick start

The following example uses one OpenAI-compatible endpoint for both embeddings and
chat completions. Replace `your-chat-model` with a model served by your endpoint.

```python
from openai import OpenAI

from memhawk import MemHawk


api_url = "http://localhost:11434/v1"
api_key = "test"

memory = MemHawk(
    api_url=api_url,
    api_key=api_key,
    embed_model="embeddinggemma-2",
    db_path="MemHawk_db",
)
chat_client = OpenAI(base_url=api_url, api_key=api_key)

history = []

try:
    prompt = "What did we decide about the database architecture?"
    messages = memory.run(prompt, history)

    response = chat_client.chat.completions.create(
        model="your-chat-model",
        messages=messages,
    )
    answer = response.choices[0].message.content or ""

    history.extend(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
    )

    # Keep the caller-owned history synchronized with MemHawk's live-history limit.
    history = memory.archive_oldest_pair_if_needed(history)
finally:
    # Persist all remaining complete exchanges before shutdown.
    memory.save_history(history)
```

`run()` returns the final message list and does not call a language model. It also
does not mutate the supplied `history` list. Your application remains responsible
for generating the answer, appending the new exchange, and retaining the returned
trimmed history when calling `archive_oldest_pair_if_needed()` directly.

## Experimental version-aware engine

The original `MemHawk` implementation remains available unchanged. An experimental
version-aware implementation can be imported separately:

```python
from memhawk.v2 import MemHawkV2

memory = MemHawkV2(
    namespace="user-123",
    collection_name="memory_v2",
)
```

`MemHawkV2` uses a separate `memory_v2` collection by default, so it does not
modify the original engine's `memory` collection. It adds:

- exact-content deduplication before embedding,
- active and superseded memory versions,
- namespace isolation,
- validity windows with `valid_from` and `valid_until`,
- lightweight recency tie-breaking,
- a configurable cap on history messages embedded for each query,
- caller-visible trimmed history through `run_with_history()`,
- and retrieved-memory instructions that explicitly treat stored text as
  untrusted factual context.

Store versioned facts with a stable semantic key:

```python
memory.remember(
    "The primary database is MySQL 8.",
    memory_key="infrastructure.primary_database",
)

memory.remember(
    "The primary database is PostgreSQL 16 with pgvector.",
    memory_key="infrastructure.primary_database",
)
```

The second call marks the MySQL memory as `superseded`. Retrieval queries only
active memories, so obsolete versions do not consume candidate slots or enter the
model context.

Archived chat pairs can provide the key through message metadata:

```python
history = [
    {
        "role": "user",
        "content": "Which database should we use?",
        "metadata": {
            "memory_key": "infrastructure.primary_database",
        },
    },
    {
        "role": "assistant",
        "content": "Use PostgreSQL 16 with pgvector.",
    },
]
```

Applications that already know their domain can alternatively provide a cheap
local resolver callback:

```python
def resolve_memory_key(pair):
    text = " ".join(message["content"] for message in pair).lower()
    if "database" in text:
        return "infrastructure.primary_database"
    return None


memory = MemHawkV2(memory_key_resolver=resolve_memory_key)
```

The resolver is deliberately not implemented as another model call. A retrieval
still uses one embedding batch and one ChromaDB query; validity filtering is
linear in the small candidate pool and happens in memory. Writes perform metadata
lookups for deduplication and version replacement but avoid embedding exact
duplicates.

By default, only the six newest history messages are embedded for retrieval. Set
`max_history_embedding_messages` to another limit, or use `0` to retrieve from the
current prompt alone:

```python
memory = MemHawkV2(max_history_embedding_messages=6)
```

Use `run_with_history()` to keep the caller-owned history synchronized:

```python
messages, history = memory.run_with_history(prompt, history)
```

Without a stable `memory_key`, exact duplicates are still removed, but semantic
contradictions cannot be identified reliably. This is intentional: silently
guessing keys from arbitrary conversation text could invalidate unrelated facts.

## Experimental hybrid engine (V3)

`MemHawkV3` keeps V2's storage model (namespaces, versions, validity windows,
deduplication, optional `memory_key`) and replaces retrieval:

```python
from memhawk.v3 import MemHawkV3

memory = MemHawkV3(namespace="user-123")
messages, history = memory.run_with_history(prompt, history)
```

- **No vector blending.** The prompt and a short textual context (the last two
  history messages plus the prompt) are embedded as separate queries in a single
  request. Prompts containing several questions get one extra query per question.
- **Hybrid candidates.** Dense neighbours for every query are combined with BM25
  matches from a local SQLite FTS5 index (`memhawk_v3_lexical.sqlite` next to the
  Chroma database; standard library only) using weighted reciprocal rank fusion.
- **Calibrated rejection.** A memory is injected only if its cosine distance to
  one of the queries is below `max_cosine_distance` and within `relative_margin`
  of that query's best match. Unrelated questions therefore receive no memory,
  and the injected context stays small.
- **Version collapse without keys.** Near-identical memories that contain the
  same rare query terms (for example the same project name) are treated as
  versions of one fact; only the newest is injected.
- **Task prompts.** For EmbeddingGemma models, the recommended query and document
  prompts are applied automatically (`query_prompt`, `document_prompt`).

V3 uses its own `memory_v3` collection because its document embeddings use a
document prompt. The thresholds were calibrated for `embeddinggemma-2` on the
benchmark's dev split; re-calibrate `max_cosine_distance` and `relative_margin`
on your own data when using another embedding model.

## Search context directly

`MemHawk`, `MemHawkV2` and `MemHawkV3` support searching stored memories with a query,
without supplying or archiving conversation history:

```python
from memhawk import MemHawk
from memhawk.v2 import MemHawkV2

memory = MemHawk()  # Or MemHawkV2() for version-aware retrieval.
documents = memory.search_context("Which database did we choose?", top_k=3)

for document in documents:
    print(document)
```

`search_context()` embeds only the query and returns a `list[str]` of matching
stored documents. It does not generate an answer or change stored memories.
Both engines apply their configured distance threshold; V2 also applies its
namespace and version-validity filters. Their default collections remain
separate (`memory` and `memory_v2`).

Omit `top_k` to use `top_k_retrieval`, or pass `collection=custom_collection`
to search a custom collection. Results are limited by `top_k` and the configured
`retrieval_per_query_k` candidate pool. An empty collection or no qualifying
matches returns `[]`; a blank query raises `ValueError`. Setting `top_k` to zero
or a negative value returns `[]` without requesting an embedding.

## Message format

History uses the standard OpenAI chat format:

```python
history = [
    {"role": "user", "content": "My preferred database is PostgreSQL."},
    {"role": "assistant", "content": "Understood."},
]
```

Only complete exchanges containing a user message followed by an assistant
message can be archived. Other messages between them are stored as part of the
same exchange.

## Configuration

```python
memory = MemHawk(
    api_url="http://localhost:11434/v1",
    api_key="test",
    embed_model="embeddinggemma-2",
    db_path="MemHawk_db",
    max_live_user_turns=6,
    top_k_retrieval=3,
    retrieval_per_query_k=5,
    max_retrieval_distance=1.2,
    current_prompt_weight=0.8,
    history_decay=0.7,
)
```

| Parameter | Default | Description |
| --- | --- | --- |
| `api_url` | `http://localhost:11434/v1` | Base URL of the OpenAI-compatible embeddings API. |
| `api_key` | `test` | API key passed to the client. Local servers may accept a placeholder. |
| `embed_model` | `embeddinggemma-2` | Model used for stored documents and retrieval queries. |
| `db_path` | `MemHawk_db` | Directory containing the persistent ChromaDB database. |
| `max_live_user_turns` | `6` | Number of user turns retained in the live conversation before older exchanges are archived. |
| `top_k_retrieval` | `3` | Maximum number of stored memories injected into the final messages. |
| `retrieval_per_query_k` | `5` | Number of candidates requested from ChromaDB before filtering. |
| `max_retrieval_distance` | `1.2` | Maximum accepted ChromaDB distance. Lower values are stricter. |
| `current_prompt_weight` | `0.8` | Share of the retrieval vector assigned to the current prompt. Must be greater than `0.5` and at most `1.0`. |
| `history_decay` | `0.7` | Exponential recency factor for history. Must be greater than `0.0` and at most `1.0`. |

Distance values depend on the embedding model and ChromaDB distance space. Tune
`max_retrieval_distance` against representative conversations rather than treating
the default as universal.

## Retrieval weighting

Given a prompt embedding `p` and history embeddings `h`, MemHawk builds the query
direction from two budgets:

```text
query = prompt_weight × p + history_budget × recency_weighted_history
history_budget = 1 - prompt_weight
```

With the defaults, the prompt receives `0.8` of the total input weight. All history
messages together receive `0.2`; within that budget, each step backwards in the
conversation multiplies a message's influence by `0.7`.

Useful presets:

```python
# Strong prompt isolation; history only provides a small hint.
focused = MemHawk(current_prompt_weight=0.9, history_decay=0.5)

# More conversational continuity while the prompt remains dominant.
contextual = MemHawk(current_prompt_weight=0.65, history_decay=0.85)

# Equal weighting among history messages, still subordinate to the prompt.
uniform_history = MemHawk(current_prompt_weight=0.8, history_decay=1.0)
```

## Public API

### `run(prompt, history, collection=None)`

Archives excess live turns, retrieves relevant memories, and returns the complete
OpenAI-style message list for the next model call.

### `retrieve_context(prompt, history=None, collection=None, top_k=None)`

Returns the relevant stored conversation documents after distance filtering.

### `search_context(query, top_k=None, collection=None)`

Searches stored documents using only the query and returns their texts. Available
in both engines; uses the same retrieval settings and filters as
`retrieve_context()` without conversation history.

### `archive_oldest_pair_if_needed(history, collection=None, save=False)`

Archives complete exchanges until the live-history limit is met and returns the
remaining history. With `save=True`, all complete exchanges are archived.

### `save_history(history, collection=None)`

Archives every remaining complete exchange. Call this during a graceful shutdown
if the current session should be available as memory later.

### `build_chat_messages(prompt, history, retrieved_docs)`

Builds the final messages without performing retrieval. Retrieved memories are
placed in a system message before the live history and current prompt.

## Persistence and collections

The default database is created in `MemHawk_db/` with a collection named
`memory`. Each archived exchange receives:

- a generated UUID,
- its embedded conversation text,
- an ISO-formatted timestamp.

You can provide another ChromaDB collection to `run()`, `retrieve_context()`,
`archive_oldest_pair_if_needed()`, or `save_history()`:

```python
custom_collection = memory.client_db.get_or_create_collection("project_alpha")
messages = memory.run(prompt, history, collection=custom_collection)
```

Always use the same embedding model and vector dimensions for documents already
stored in a collection.

## Optional interactive demo

The built-in `demo()` method uses the separate `ollama` Python client for chat
generation. Install it and ensure both the configured embedding model and chosen
chat model are available on your Ollama server:

```bash
python -m pip install ollama
python -c "from memhawk import MemHawk; MemHawk().demo(model='qwen3.5')"
```

Enter `exit` or `quit` to stop. Remaining history is saved during shutdown.

## Benchmark

The benchmark measures what matters in a real chat application, not how well an
engine fits a fixed list of questions. Every engine receives raw conversations
turn by turn, exactly as an application would drive it (`run()` per turn,
`save_history()` at the end of each session). Questions ("probes") are asked
between sessions. Quality, cost per turn, latency and storage growth are measured
in the same run.

### What it measures

Each probe is scored from the evidence (the fact values) contained in the
retrieved memories, not from document IDs, so an engine may store and chunk
memories however it likes.

| Metric | Meaning |
| --- | --- |
| Success | Strict: every expected fact retrieved, no stale/conflicting memory injected, and nothing injected for unanswerable questions. Reported with a 95% bootstrap interval. |
| Recall, MRR | Share of required facts found, and rank of the first relevant memory. |
| Reject | Unanswerable questions that correctly received no memory. |
| Stale | Probes where an outdated or conflicting memory was injected without the correct one next to it. |
| CtxPrec, Tok/q | Share of injected context that is actually relevant, and injected tokens per question. |
| Cost per turn | Embedding requests, embedded texts and tokens, vector-store calls, p50/p95 latency, and engine time excluding the embedding server. |
| Storage | Stored documents per 100 turns and exact duplicates. |

Probe kinds cover direct questions, facts that changed over time, German questions
about English memories and vice versa, pronoun follow-ups that need the live
history, explicit topic switches against misleading history, unrelated noisy
history, questions needing two facts, name variants (typos, German genitive
forms such as "Asters Deadline", German city names and short company names),
and two kinds of unanswerable questions (an unknown entity of a known type, and
a topic that was never discussed). Name variants guard against rules that only
work when a name is spelled exactly as stored.

### Guarding against overfitting

- **Generated scenarios** (`benchmarks/generator.py`): each seed creates new
  entities, values, orderings, filler conversations and probes. Look-alike
  entities (Aster/Astra, Kyoto/Tokyo, two pets called Luna) and facts that change
  over time are built in.
- **Disjoint splits**: every phrasing template, entity and filler exchange exists
  in a `dev` pool and a separate `holdout` pool. Tune on `dev`; judge on
  `holdout`. Holdout failures are hidden in the console and in the JSON report
  unless `--reveal-holdout` is passed.
- **Hand-written scenarios** (`benchmarks/data/`): messy, realistic chats in
  German and English with long answers, implicit decisions and typos, also split
  into dev and holdout.
- **Statistics**: bootstrap confidence intervals and a paired comparison against
  the first engine show whether a difference is larger than noise.
- **No oracle metadata**: engines only see the conversation. `v2-keys` is a
  separate, clearly labelled upper bound that receives perfect `memory_key`
  annotations, so you can see how much V2 depends on information a real
  application rarely has.

### Running it

From a source checkout, with an OpenAI-compatible embedding endpoint at
`http://localhost:11434/v1`:

```bash
python benchmarks/run_benchmark.py --engines v1,v2,v2-keys
```

Useful options:

```bash
# Larger memory stores and more seeds for tighter confidence intervals
python benchmarks/run_benchmark.py --size large --seeds 5

# Another embedding model or endpoint
python benchmarks/run_benchmark.py --embed-model nomic-embed-text-v2-moe

# Try an engine setting (any constructor argument)
python benchmarks/run_benchmark.py --set v2.max_retrieval_distance=1.0

# Only the dev split while tuning, with more failure details
python benchmarks/run_benchmark.py --splits dev --show-failures 30

# Harness smoke test without an embedding server (quality numbers meaningless)
python benchmarks/run_benchmark.py --offline --size small --seeds 1
```

The API key can be supplied with `--api-key` or `MEMHAWK_API_KEY`;
`MEMHAWK_API_URL` and `MEMHAWK_EMBED_MODEL` are also supported.

Write a JSON report and enforce quality gates (evaluated on the holdout split for
every engine) in CI:

```bash
python benchmarks/run_benchmark.py \
  --json-output benchmark-report.json \
  --min-success 0.5 --min-rejection 0.5 --max-contamination 0.3
```

### Reference results

`embeddinggemma-2`, `--size medium --seeds 3`, generated and hand-written
scenarios, 724 chat turns. Success on the holdout split (184 probes), with the
95% bootstrap interval:

| Engine | Success | Reject | Stale | Tokens/question | Embedded texts/turn | Turn latency p50 |
| --- | --- | --- | --- | --- | --- | --- |
| v1 | 46.2% (39-53%) | 0% | 90% | 94 | 6.4 | 62 ms |
| v2 | 46.2% (39-53%) | 0% | 90% | 94 | 4.8 | 62 ms |
| v2-keys (oracle) | 65.8% (59-72%) | 0% | 31% | 94 | 4.8 | 62 ms |
| v3 | 66.3% (59-73%) | 50% | 56% | 58 | 1.8 | 36 ms |

V3 vs. V1 on identical holdout probes: +20.1 points (95% CI +13.0 to +27.2).
V3 matches V2 with perfect memory keys (+0.5 points, not significant) without
needing any keys. Without memory keys, V2 retrieves exactly what V1 retrieves.
"Stale" counts probes where an outdated version or a memory about a different
entity was injected next to (or instead of) the correct one.

Known weak spots: questions about unknown entities of a known type (for example
an unlisted project's deadline), pronoun follow-ups and explicit topic switches
for all engines; for V3 additionally short German questions with inflected names
("Was steht auf Lunas Rezept?"), which its distance gate can reject.

### Adding scenarios and engines

Project-specific conversations can be added with `--scenario-file my.json`, using
the format documented in `benchmarks/scenarios.py`. Each probe lists the evidence
it `expect`s and, optionally, stale or conflicting evidence it must not get
(`forbid`). Scenarios are validated: expected evidence must have been said before
the probe and must not appear in the question or its history.

To benchmark a new engine, subclass `EngineAdapter` in `benchmarks/engines.py`
and register it in `ENGINES`.

## Development and tests

Run the test suite with the project environment active:

```bash
python -m unittest discover -s tests -v
```

Or run it directly in the `memhawk` Conda environment:

```bash
conda run -n memhawk python -m unittest discover -s tests -v
```

The tests cover prompt dominance, history recency, embedding magnitude, no-history
behavior, the query vector passed into retrieval, scenario generation and
validation, split separation, name-variant probes, scoring, and an offline benchmark run. V3 tests cover
version collapse without keys, rejection of unrelated questions, embedding request
count, and the lexical index. Version-aware tests additionally cover
supersession, deduplication, namespace isolation, repeated archival, and validity
windows.

## Project structure

```text
MemHawk/
├── benchmarks/
│   ├── data/                    # Hand-written dev and holdout scenarios
│   ├── engines.py               # Engine adapters and cost instrumentation
│   ├── generator.py             # Seeded scenario generator
│   ├── metrics.py               # Scoring and bootstrap statistics
│   ├── run_benchmark.py         # Benchmark CLI
│   └── scenarios.py             # Scenario format and validation
├── memhawk/
│   ├── __init__.py              # Original implementation and optional demo
│   ├── v2.py                    # Experimental version-aware implementation
│   └── v3.py                    # Experimental hybrid retrieval implementation
├── tests/
│   ├── test_benchmark.py
│   ├── test_retrieval_embedding.py
│   ├── test_search_context.py
│   ├── test_v2.py
│   └── test_v3.py
├── requirements.txt
├── setup.py
├── LICENCE
└── README.md
```

## Roadmap

- [ ] Add memory namespaces for users, sessions, and projects
- [ ] Support metadata filters during retrieval
- [ ] Add explicit APIs for updating, deleting, and forgetting memories
- [ ] Introduce duplicate and contradiction detection
- [ ] Evaluate multi-stage retrieval, MMR, and optional reranking
- [ ] Support importance-aware memories in addition to relevance and recency
- [ ] Provide asynchronous and batch-oriented APIs
- [x] Build a reproducible evaluation suite for retrieval quality, latency, and
  context reduction

## Operational notes

- MemHawk stores conversation content unencrypted in the configured local database.
  Do not archive secrets or regulated data without appropriate safeguards.
- Changing embedding models for an existing collection may cause dimension errors
  or inconsistent retrieval quality. Use a new collection or database when needed.
- Retrieval adds memory as a system message. Make sure this matches the trust and
  instruction hierarchy of the model serving your application.
- `save_history()` stores complete exchanges only; an unanswered final user message
  remains unarchived.

## License

MemHawk is licensed under the [Apache License 2.0](LICENCE).
