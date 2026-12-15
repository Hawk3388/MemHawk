import copy
import json
import tempfile
import unittest
from pathlib import Path

import chromadb

from benchmarks.engines import ENGINES, EngineAdapter, HashingEmbeddings
from benchmarks.generator import SIZES, SLOT_TYPES, generate_scenario
from benchmarks.metrics import bootstrap_ci, paired_difference, score_probe
from benchmarks.run_benchmark import main, run_scenario
from benchmarks.scenarios import load_handwritten, normalize, validate_scenario


def all_probes(scenario):
    for checkpoint in scenario["checkpoints"]:
        yield from checkpoint["probes"]


class GeneratorTests(unittest.TestCase):
    def test_generated_scenarios_are_valid_for_every_size(self):
        for size in SIZES:
            for split in ("dev", "holdout"):
                for seed in range(5):
                    with self.subTest(size=size, split=split, seed=seed):
                        validate_scenario(generate_scenario(seed, split, size))

    def test_generation_is_deterministic_and_seed_dependent(self):
        self.assertEqual(generate_scenario(3, "dev"), generate_scenario(3, "dev"))
        self.assertNotEqual(generate_scenario(3, "dev"), generate_scenario(4, "dev"))

    def test_evidence_only_appears_in_turns_that_state_a_fact(self):
        for split in ("dev", "holdout"):
            scenario = generate_scenario(7, split, "medium")
            turns = [t for s in scenario["sessions"] for t in s["turns"]]
            markers = {
                normalize(marker)
                for probe in all_probes(scenario)
                for marker in probe["expect"] + probe["forbid"]
            }
            for marker in markers:
                for turn in turns:
                    text = normalize(f"{turn['user']} {turn['assistant']}")
                    if marker in text:
                        self.assertTrue(
                            turn["memory_keys"],
                            f"{marker!r} leaks into an untagged turn: {turn}",
                        )

    def test_dev_and_holdout_share_no_phrasing_or_entities(self):
        dev_queries, holdout_queries = set(), set()
        dev_turns, holdout_turns = set(), set()
        for seed in range(8):
            for split, queries, turns in (
                ("dev", dev_queries, dev_turns),
                ("holdout", holdout_queries, holdout_turns),
            ):
                scenario = generate_scenario(seed, split, "small")
                queries.update(probe["query"] for probe in all_probes(scenario))
                turns.update(
                    turn["user"] for s in scenario["sessions"] for turn in s["turns"]
                )
        self.assertFalse(dev_queries & holdout_queries)
        self.assertFalse(dev_turns & holdout_turns)
        for slot in SLOT_TYPES:
            dev = set(slot.entities[0::2])
            holdout = set(slot.entities[1::2])
            self.assertFalse(dev & holdout, slot.name)

    def test_scenarios_cover_all_probe_kinds(self):
        kinds = {probe["kind"] for probe in all_probes(generate_scenario(0, "dev"))}
        self.assertTrue(
            {
                "direct", "updated", "crosslingual", "followup", "topic_switch",
                "noisy_history", "multi", "typo", "inflection", "alias",
                "negative_entity", "negative_slot",
            }
            <= kinds
        )

    def test_name_variant_queries_differ_from_the_stored_name(self):
        for split in ("dev", "holdout"):
            for seed in range(5):
                scenario = generate_scenario(seed, split)
                stated = " ".join(
                    turn["user"] for s in scenario["sessions"] for turn in s["turns"]
                ).split()
                stated_words = {w.strip(".,:;?!").casefold() for w in stated}
                for probe in all_probes(scenario):
                    if probe["kind"] not in ("typo", "inflection", "alias"):
                        continue
                    words = {w.strip(".,:;?!").casefold() for w in probe["query"].split()}
                    if probe["kind"] == "alias":
                        continue  # short names are a prefix of the stored name
                    self.assertTrue(words - stated_words, probe["query"])


class ScenarioValidationTests(unittest.TestCase):
    def base(self):
        return {
            "id": "s",
            "split": "dev",
            "sessions": [
                {"day": 0, "turns": [{"user": "We use Kafka.", "assistant": "Noted."}]}
            ],
            "checkpoints": [
                {
                    "after_session": 0,
                    "probes": [
                        {"id": "p", "kind": "direct", "query": "Which queue?", "expect": ["Kafka"]}
                    ],
                }
            ],
        }

    def test_valid_scenario_passes(self):
        validate_scenario(self.base())

    def test_rejects_evidence_leaking_into_query(self):
        scenario = self.base()
        scenario["checkpoints"][0]["probes"][0]["query"] = "Do we use Kafka?"
        with self.assertRaises(ValueError):
            validate_scenario(scenario)

    def test_rejects_evidence_that_was_never_stated(self):
        scenario = self.base()
        scenario["checkpoints"][0]["probes"][0]["expect"] = ["RabbitMQ"]
        with self.assertRaises(ValueError):
            validate_scenario(scenario)

    def test_handwritten_scenarios_load_for_both_splits(self):
        scenarios = load_handwritten()
        self.assertEqual({s["split"] for s in scenarios}, {"dev", "holdout"})
        self.assertTrue(all(list(all_probes(s)) for s in scenarios))


class ScoringTests(unittest.TestCase):
    def test_hit_with_stale_memory_is_contaminated(self):
        probe = {"expect": ["PostgreSQL 16"], "forbid": ["MySQL 8"]}
        result = score_probe(probe, ["We use MySQL 8.", "We now use PostgreSQL 16."])
        self.assertTrue(result["hit"])
        self.assertTrue(result["contaminated"])
        self.assertFalse(result["success"])
        self.assertEqual(result["reciprocal_rank"], 0.5)

    def test_document_mentioning_old_and_new_value_is_not_stale(self):
        probe = {"expect": ["PostgreSQL 16"], "forbid": ["MySQL 8"]}
        result = score_probe(probe, ["We switched from MySQL 8 to PostgreSQL 16."])
        self.assertTrue(result["success"])

    def test_partial_multi_recall_fails(self):
        result = score_probe({"expect": ["A1", "B2"]}, ["only a1 here"])
        self.assertEqual(result["recall"], 0.5)
        self.assertFalse(result["success"])

    def test_negative_probe_requires_empty_result(self):
        self.assertTrue(score_probe({"expect": []}, [])["success"])
        self.assertFalse(score_probe({"expect": []}, ["anything"])["success"])

    def test_bootstrap_and_paired_difference(self):
        low, high = bootstrap_ci([1.0] * 8 + [0.0] * 2, resamples=500)
        self.assertLessEqual(low, 0.8)
        self.assertGreaterEqual(high, 0.8)
        baseline = [{"uid": str(i), "success": False} for i in range(30)]
        candidate = [{"uid": str(i), "success": True} for i in range(30)]
        difference = paired_difference(baseline, candidate, resamples=200)
        self.assertEqual(difference["difference"], 1.0)
        self.assertTrue(difference["significant"])


class PerfectAdapter(EngineAdapter):
    """Answers every probe with its expected evidence (scoring sanity check)."""

    name = "perfect"
    answers = []

    def __init__(self, embeddings, collection, embed_model, overrides=None):
        self.collection = collection

    def chat_turn(self, turn, history):
        return history

    def end_session(self, history):
        pass

    def retrieve(self, query, history, top_k):
        expected_query, expect = self.answers.pop(0)
        assert expected_query == query
        return [f"memory: {marker}" for marker in expect]


class HarnessTests(unittest.TestCase):
    def test_perfect_engine_scores_full_marks(self):
        scenario = copy.deepcopy(generate_scenario(1, "dev", "small"))
        PerfectAdapter.answers = [
            (probe["query"], probe["expect"]) for probe in all_probes(scenario)
        ]
        chroma = chromadb.EphemeralClient()
        outcome = run_scenario(
            PerfectAdapter, scenario, HashingEmbeddings(), chroma, "m", {}, None
        )
        self.assertTrue(outcome["results"])
        self.assertTrue(all(result["success"] for result in outcome["results"]))

    def test_cli_runs_offline_and_writes_report(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            code = main(
                [
                    "--offline", "--size", "small", "--seeds", "1",
                    "--suites", "generated", "--engines", "v1,v2",
                    "--bootstrap", "50", "--show-failures", "0",
                    "--json-output", str(output),
                ]
            )
            self.assertEqual(code, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(set(report["engines"]), {"v1", "v2"})
        v2 = report["engines"]["v2"]
        self.assertGreater(v2["costs"]["turn"]["embed_requests"], 0)
        self.assertEqual(set(v2["quality"]), {"dev", "holdout"})
        holdout = [r for r in v2["results"] if r["split"] == "holdout"]
        self.assertTrue(holdout)
        self.assertNotIn("query", holdout[0])

    def test_all_registered_engines_have_unique_names(self):
        self.assertEqual(set(ENGINES), {"v1", "v2", "v2-keys", "v3"})


if __name__ == "__main__":
    unittest.main()
