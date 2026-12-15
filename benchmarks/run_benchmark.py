"""Benchmark MemHawk engines by replaying realistic chat scenarios.

Every engine receives the raw conversation turn by turn, exactly like a chat
application would drive it. Probes are asked between sessions and scored from
the evidence contained in the retrieved memories. Quality, cost per turn,
latency and storage growth are measured in the same run.

Tune on the ``dev`` split. Judge on the ``holdout`` split, whose phrasings,
entities and filler conversations never appear in ``dev``.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmarks.engines import (  # noqa: E402
    ENGINES,
    HashingEmbeddings,
    InstrumentedCollection,
    InstrumentedEmbeddings,
    Meter,
)
from benchmarks.generator import SIZES, SPLITS, generate_suite  # noqa: E402
from benchmarks.metrics import (  # noqa: E402
    CHARS_PER_TOKEN,
    breakdown,
    paired_difference,
    score_probe,
    summarize_costs,
    summarize_probes,
)
from benchmarks.scenarios import (  # noqa: E402
    load_handwritten,
    load_scenario_file,
    normalize,
)

BASE_TIME = datetime(2026, 1, 5, 9, 0, tzinfo=timezone.utc)
SUITES = ("generated", "handwritten")
KIND_ORDER = (
    "direct", "updated", "crosslingual", "followup", "topic_switch",
    "noisy_history", "multi", "typo", "inflection", "alias",
    "negative_entity", "negative_slot",
)


# -- scenario execution -----------------------------------------------------

def _measured(
    meter: Meter, sink: list[dict[str, Any]], function: Callable, *args: Any
) -> Any:
    before = meter.snapshot()
    started = time.perf_counter()
    result = function(*args)
    record = meter.delta(before)
    record["wall_ms"] = (time.perf_counter() - started) * 1000.0
    sink.append(record)
    return result


def run_scenario(
    adapter_cls: type,
    scenario: dict[str, Any],
    embeddings: Any,
    chroma: Any,
    embed_model: str,
    overrides: dict[str, Any],
    top_k: int | None,
) -> dict[str, Any]:
    meter = Meter()
    raw_collection = chroma.create_collection(f"bench-{uuid.uuid4().hex}")
    try:
        adapter = adapter_cls(
            InstrumentedEmbeddings(embeddings, meter),
            InstrumentedCollection(raw_collection, meter),
            embed_model,
            overrides,
        )
        probes_by_session: dict[int, list[dict[str, Any]]] = {}
        for checkpoint in scenario.get("checkpoints", []):
            probes_by_session.setdefault(checkpoint["after_session"], []).extend(
                checkpoint["probes"]
            )

        turn_costs: list[dict[str, Any]] = []
        session_costs: list[dict[str, Any]] = []
        probe_costs: list[dict[str, Any]] = []
        results: list[dict[str, Any]] = []
        turns = 0
        for index, session in enumerate(scenario["sessions"]):
            adapter.set_time(BASE_TIME + timedelta(days=session.get("day", index)))
            history: list[dict[str, Any]] = []
            for turn in session["turns"]:
                history = _measured(meter, turn_costs, adapter.chat_turn, turn, history)
                turns += 1
            _measured(meter, session_costs, adapter.end_session, history)

            for probe in probes_by_session.get(index, []):
                documents = _measured(
                    meter,
                    probe_costs,
                    adapter.retrieve,
                    probe["query"],
                    probe.get("history", []),
                    top_k,
                )
                result = score_probe(probe, documents)
                result.update(
                    uid=f"{scenario['id']}/{probe['id']}",
                    scenario=scenario["id"],
                    suite=scenario.get("suite", "custom"),
                    split=scenario["split"],
                    kind=probe["kind"],
                    query=probe["query"],
                    expect=probe.get("expect", []),
                    forbid=probe.get("forbid", []),
                    retrieved=documents,
                )
                results.append(result)

        stored = raw_collection.get(include=["documents"]).get("documents") or []
        storage = {
            "turns": turns,
            "documents": len(stored),
            "chars": sum(len(document) for document in stored),
            "duplicates": len(stored) - len({normalize(d) for d in stored}),
        }
    finally:
        chroma.delete_collection(raw_collection.name)

    return {
        "results": results,
        "turn_costs": turn_costs,
        "session_costs": session_costs,
        "probe_costs": probe_costs,
        "storage": storage,
        "settings": adapter.configuration(),
    }


def evaluate_engine(
    name: str,
    scenarios: list[dict[str, Any]],
    embeddings: Any,
    chroma: Any,
    args: argparse.Namespace,
    overrides: dict[str, Any],
) -> dict[str, Any]:
    adapter_cls = ENGINES[name]
    results: list[dict[str, Any]] = []
    turn_costs: list[dict[str, Any]] = []
    session_costs: list[dict[str, Any]] = []
    probe_costs: list[dict[str, Any]] = []
    storage = {"turns": 0, "documents": 0, "chars": 0, "duplicates": 0}
    settings: dict[str, Any] = {}

    for position, scenario in enumerate(scenarios, start=1):
        print(
            f"[{name}] {position}/{len(scenarios)} {scenario['id']}",
            file=sys.stderr,
            flush=True,
        )
        outcome = run_scenario(
            adapter_cls, scenario, embeddings, chroma,
            args.embed_model, overrides, args.top_k,
        )
        results += outcome["results"]
        turn_costs += outcome["turn_costs"]
        session_costs += outcome["session_costs"]
        probe_costs += outcome["probe_costs"]
        for key in storage:
            storage[key] += outcome["storage"][key]
        settings = outcome["settings"]

    splits = sorted({r["split"] for r in results})
    return {
        "description": adapter_cls.description,
        "settings": settings,
        "quality": {
            split: summarize_probes(
                [r for r in results if r["split"] == split], args.bootstrap
            )
            for split in splits
        },
        "by_kind": {
            split: breakdown([r for r in results if r["split"] == split], "kind")
            for split in splits
        },
        "by_suite": {
            split: breakdown([r for r in results if r["split"] == split], "suite")
            for split in splits
        },
        "costs": {
            "turn": summarize_costs(turn_costs),
            "session_end": summarize_costs(session_costs),
            "probe": summarize_costs(probe_costs),
        },
        "storage": {
            **storage,
            "documents_per_100_turns": (
                100.0 * storage["documents"] / storage["turns"]
                if storage["turns"] else None
            ),
            "stored_tokens_per_turn": (
                storage["chars"] / CHARS_PER_TOKEN / storage["turns"]
                if storage["turns"] else None
            ),
        },
        "results": results,
    }


def build_scenarios(args: argparse.Namespace) -> list[dict[str, Any]]:
    splits = tuple(args.splits)
    scenarios: list[dict[str, Any]] = []
    if "generated" in args.suites:
        seeds = list(range(args.seed_offset, args.seed_offset + args.seeds))
        scenarios += generate_suite(seeds, splits, args.size)
    if "handwritten" in args.suites:
        scenarios += load_handwritten(splits)
    for path in args.scenario_file:
        scenarios += [s for s in load_scenario_file(path) if s["split"] in splits]
    return scenarios


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    import chromadb

    scenarios = build_scenarios(args)
    if not scenarios:
        raise SystemExit("No scenarios selected")

    if args.offline:
        embeddings: Any = HashingEmbeddings()
    else:
        from openai import OpenAI

        embeddings = OpenAI(base_url=args.api_url, api_key=args.api_key).embeddings
        for _ in range(args.warmup_runs):
            embeddings.create(model=args.embed_model, input="warm-up")

    chroma = chromadb.EphemeralClient()
    engines = {}
    for name in args.engines:
        engines[name] = evaluate_engine(
            name, scenarios, embeddings, chroma, args, args.overrides.get(name, {})
        )

    comparisons = []
    names = list(engines)
    for candidate in names[1:]:
        for split in args.splits:
            baseline_results = [
                r for r in engines[names[0]]["results"] if r["split"] == split
            ]
            candidate_results = [
                r for r in engines[candidate]["results"] if r["split"] == split
            ]
            difference = paired_difference(
                baseline_results, candidate_results, args.bootstrap
            )
            if difference:
                comparisons.append(
                    {
                        "baseline": names[0],
                        "candidate": candidate,
                        "split": split,
                        **difference,
                    }
                )

    return {
        "benchmark": "memhawk-replay",
        "configuration": {
            "engines": names,
            "suites": list(args.suites),
            "splits": list(args.splits),
            "size": args.size,
            "seeds": list(range(args.seed_offset, args.seed_offset + args.seeds)),
            "embedding": "offline-hashing" if args.offline else args.embed_model,
            "api_url": None if args.offline else args.api_url,
            "top_k": args.top_k,
            "scenarios": len(scenarios),
            "turns": sum(
                len(session["turns"])
                for scenario in scenarios
                for session in scenario["sessions"]
            ),
        },
        "engines": engines,
        "comparisons": comparisons,
    }


# -- reporting --------------------------------------------------------------

def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


def _num(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _ci(interval: tuple[float, float] | None) -> str:
    if not interval:
        return "-"
    return f"{interval[0]:.0%}-{interval[1]:.0%}"


def print_report(report: dict[str, Any], args: argparse.Namespace) -> None:
    config = report["configuration"]
    engines = report["engines"]
    print(
        f"\nMemHawk replay benchmark | embedding={config['embedding']} | "
        f"size={config['size']} | seeds={len(config['seeds'])} | "
        f"scenarios={config['scenarios']} | turns={config['turns']}"
    )
    if config["embedding"] == "offline-hashing":
        print("NOTE: offline hashing embeddings - quality numbers are not meaningful.")

    for split in config["splits"]:
        label = "TUNE ON THIS" if split == "dev" else "REPORT THIS"
        print(f"\n== Quality: {split} ({label}) ==")
        print(
            f"{'Engine':<10} {'Probes':>6} {'Success':>8} {'95% CI':>9} "
            f"{'Recall':>7} {'MRR':>6} {'Reject':>7} {'Stale':>6} "
            f"{'CtxPrec':>8} {'Tok/q':>6} {'Docs/q':>6}"
        )
        for name, data in engines.items():
            q = data["quality"].get(split)
            if not q:
                continue
            print(
                f"{name:<10} {q['probes']:>6} {_pct(q['success']):>8} "
                f"{_ci(q['success_ci']):>9} {_pct(q['recall']):>7} "
                f"{_num(q['mrr']):>6} {_pct(q['rejection']):>7} "
                f"{_pct(q['contamination']):>6} {_pct(q['context_precision']):>8} "
                f"{_num(q['tokens_per_probe'], 0):>6} {_num(q['returned'], 1):>6}"
            )

        print(f"\nSuccess by probe kind ({split}):")
        header = f"{'Kind':<16}" + "".join(f"{name:>10}" for name in engines)
        print(header)
        kinds = sorted(
            {k for data in engines.values() for k in data["by_kind"].get(split, {})},
            key=lambda k: (KIND_ORDER.index(k) if k in KIND_ORDER else 99, k),
        )
        for kind in kinds:
            row = f"{kind:<16}"
            for data in engines.values():
                group = data["by_kind"].get(split, {}).get(kind)
                row += f"{_pct(group['success']) if group else '-':>10}"
            row += f"   (n={next(d['by_kind'][split][kind]['probes'] for d in engines.values() if kind in d['by_kind'].get(split, {}))})"
            print(row)
        suites = sorted(
            {s for data in engines.values() for s in data["by_suite"].get(split, {})}
        )
        for suite in suites:
            row = f"{'suite:' + suite:<16}"
            for data in engines.values():
                group = data["by_suite"].get(split, {}).get(suite)
                row += f"{_pct(group['success']) if group else '-':>10}"
            print(row)

    print("\n== Cost (per chat turn | per probe) ==")
    print(
        f"{'Engine':<10} {'EmbReq':>7} {'EmbIn':>6} {'EmbTok':>7} {'DB':>5} "
        f"{'ms p50':>7} {'ms p95':>7} {'own ms':>7} | {'EmbIn':>6} {'ms p50':>7} "
        f"{'ms p95':>7} | {'Docs/100t':>9} {'Dup':>4}"
    )
    for name, data in engines.items():
        turn = data["costs"]["turn"]
        probe = data["costs"]["probe"]
        storage = data["storage"]
        print(
            f"{name:<10} {_num(turn.get('embed_requests')):>7} "
            f"{_num(turn.get('embed_inputs'), 1):>6} {_num(turn.get('embed_tokens'), 0):>7} "
            f"{_num(turn.get('db_calls'), 1):>5} {_num(turn.get('wall_ms_p50'), 1):>7} "
            f"{_num(turn.get('wall_ms_p95'), 1):>7} {_num(turn.get('engine_ms_mean'), 1):>7} | "
            f"{_num(probe.get('embed_inputs'), 1):>6} {_num(probe.get('wall_ms_p50'), 1):>7} "
            f"{_num(probe.get('wall_ms_p95'), 1):>7} | "
            f"{_num(storage['documents_per_100_turns'], 1):>9} {storage['duplicates']:>4}"
        )
    print(
        "EmbTok = embedded tokens (chars/4); own ms = wall time minus time "
        "spent waiting for embeddings."
    )

    if report["comparisons"]:
        print("\n== Paired comparison (success rate, same probes) ==")
        for c in report["comparisons"]:
            verdict = "significant" if c["significant"] else "not significant"
            print(
                f"{c['candidate']} vs {c['baseline']} [{c['split']}]: "
                f"{c['difference']:+.1%} (95% CI {c['ci'][0]:+.1%} to {c['ci'][1]:+.1%}), "
                f"wins {c['wins']} / losses {c['losses']} -> {verdict}"
            )

    if args.show_failures:
        visible = set(config["splits"]) if args.reveal_holdout else {"dev"}
        for name, data in engines.items():
            failures = [
                r for r in data["results"] if not r["success"] and r["split"] in visible
            ]
            if not failures:
                continue
            print(f"\n== Failures for {name} ({', '.join(sorted(visible))}) ==")
            for r in failures[: args.show_failures]:
                if r["negative"]:
                    reason = f"false positive ({r['returned']} docs)"
                elif not r["hit"]:
                    reason = "miss"
                elif not r["complete"]:
                    reason = "partial recall"
                else:
                    reason = "stale/conflicting memory injected"
                print(f"- {r['uid']} [{r['kind']}] {reason}")
                print(f"    query:  {r['query']}")
                print(f"    expect: {r['expect']}  forbid: {r['forbid']}")
                for document in r["retrieved"]:
                    print(f"    got:    {' '.join(document.split())[:150]}")
            if len(failures) > args.show_failures:
                print(f"  ... {len(failures) - args.show_failures} more")
        if not args.reveal_holdout and "holdout" in config["splits"]:
            print(
                "\nHoldout failures are hidden on purpose. Fix problems seen on dev "
                "and use holdout only to confirm (--reveal-holdout to override)."
            )


def strip_holdout_details(report: dict[str, Any]) -> None:
    for data in report["engines"].values():
        for result in data["results"]:
            if result["split"] == "holdout":
                for key in ("query", "expect", "forbid", "retrieved"):
                    result.pop(key, None)


# -- command line -----------------------------------------------------------

def parse_overrides(values: list[str]) -> dict[str, dict[str, Any]]:
    overrides: dict[str, dict[str, Any]] = {}
    for item in values:
        target, _, raw_value = item.partition("=")
        engine, _, setting = target.partition(".")
        if not engine or not setting or not raw_value:
            raise SystemExit(f"--set expects ENGINE.setting=value, got {item!r}")
        if engine not in ENGINES:
            raise SystemExit(f"--set refers to unknown engine {engine!r}")
        try:
            value: Any = ast.literal_eval(raw_value)
        except (ValueError, SyntaxError):
            value = raw_value
        overrides.setdefault(engine, {})[setting] = value
    return overrides


def _csv(choices: tuple[str, ...]) -> Callable[[str], list[str]]:
    def parse(value: str) -> list[str]:
        items = [item.strip() for item in value.split(",") if item.strip()]
        unknown = [item for item in items if item not in choices]
        if unknown or not items:
            raise argparse.ArgumentTypeError(
                f"choose from {', '.join(choices)} (got {value!r})"
            )
        return items

    return parse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Replay chat scenarios through MemHawk engines and measure retrieval "
            "quality, cost and storage."
        )
    )
    parser.add_argument("--engines", type=_csv(tuple(ENGINES)), default=["v1", "v2"])
    parser.add_argument("--suites", type=_csv(SUITES), default=list(SUITES))
    parser.add_argument("--splits", type=_csv(SPLITS), default=list(SPLITS))
    parser.add_argument("--size", choices=sorted(SIZES), default="medium")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument(
        "--scenario-file", type=Path, action="append", default=[],
        help="Extra scenarios in the documented JSON format (repeatable).",
    )
    parser.add_argument(
        "--api-url", default=os.getenv("MEMHAWK_API_URL", "http://localhost:11434/v1")
    )
    parser.add_argument("--api-key", default=os.getenv("MEMHAWK_API_KEY", "test"))
    parser.add_argument(
        "--embed-model", default=os.getenv("MEMHAWK_EMBED_MODEL", "embeddinggemma-2")
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="Use deterministic hashing embeddings (harness tests only).",
    )
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument(
        "--top-k", type=int, default=None,
        help="Override the number of memories each engine returns.",
    )
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[],
        metavar="ENGINE.setting=value",
        help="Engine constructor setting, e.g. v2.max_retrieval_distance=1.0",
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--show-failures", type=int, default=10)
    parser.add_argument("--reveal-holdout", action="store_true")
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--gate-split", choices=SPLITS, default="holdout")
    parser.add_argument("--min-success", type=float, default=0.0)
    parser.add_argument("--min-recall", type=float, default=0.0)
    parser.add_argument("--min-rejection", type=float, default=0.0)
    parser.add_argument("--max-contamination", type=float, default=1.0)
    return parser


def check_gates(report: dict[str, Any], args: argparse.Namespace) -> list[str]:
    failures = []
    for name, data in report["engines"].items():
        quality = data["quality"].get(args.gate_split)
        if quality is None:
            continue
        checks = [
            ("success", quality["success"], args.min_success, True),
            ("recall", quality["recall"], args.min_recall, True),
            ("rejection", quality["rejection"], args.min_rejection, True),
            ("contamination", quality["contamination"], args.max_contamination, False),
        ]
        for label, value, limit, minimum in checks:
            if value is None:
                continue
            if (minimum and value < limit) or (not minimum and value > limit):
                relation = "below" if minimum else "above"
                failures.append(
                    f"{name}: {label} {value:.3f} is {relation} {limit:.3f} "
                    f"({args.gate_split})"
                )
    return failures


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.seeds < 1:
        raise SystemExit("--seeds must be at least 1")
    if args.top_k is not None and args.top_k < 1:
        raise SystemExit("--top-k must be at least 1")
    for label in ("min_success", "min_recall", "min_rejection", "max_contamination"):
        if not 0.0 <= getattr(args, label) <= 1.0:
            raise SystemExit(f"--{label.replace('_', '-')} must be between 0 and 1")
    args.overrides = parse_overrides(args.overrides)

    report = run_benchmark(args)
    print_report(report, args)

    if args.json_output:
        if not args.reveal_holdout:
            strip_holdout_details(report)
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"\nJSON report: {args.json_output}")

    failures = check_gates(report, args)
    for failure in failures:
        print(f"FAILED: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
