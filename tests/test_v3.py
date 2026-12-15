import math
import types
import unittest
import uuid

import chromadb

from memhawk.v3 import MemHawkV3, tokenize

AXES = ("deadline", "database", "allergy")


class AxisEmbeddings:
    """Maps texts onto topic axes; unrelated texts land on their own axis."""

    def __init__(self):
        self.calls = []

    def create(self, model, input):
        texts = [input] if isinstance(input, str) else list(input)
        self.calls.append(texts)
        return types.SimpleNamespace(
            data=[types.SimpleNamespace(embedding=self._embed(t)) for t in texts]
        )

    def _embed(self, text):
        lowered = text.lower()
        vector = [0.0] * (len(AXES) + 1)
        for index, word in enumerate(AXES):
            if word in lowered or (word == "deadline" and "due" in lowered):
                vector[index] = 1.0
        if not any(vector):
            vector[-1] = 1.0
        norm = math.sqrt(sum(v * v for v in vector))
        return [v / norm for v in vector]


def make_engine(collection=None, **kwargs):
    collection = collection or chromadb.Client().get_or_create_collection(
        f"v3-{uuid.uuid4().hex}"
    )
    embeddings = AxisEmbeddings()
    engine = MemHawkV3(
        api_client=types.SimpleNamespace(embeddings=embeddings),
        collection=collection,
        namespace="test",
        embed_model="test",
        lexical_index_path=":memory:",
        **kwargs,
    )
    return engine, embeddings, collection


class MemHawkV3Tests(unittest.TestCase):
    def test_newest_version_wins_without_memory_key(self):
        engine, _, _ = make_engine()
        engine.remember("The deadline for project Aster is May 3.")
        engine.remember("Project Astra has its deadline on July 9.")
        engine.remember("Change of plans: the project Aster deadline moved to June 5.")
        engine.remember("We use PostgreSQL as our database.")

        documents = engine.retrieve_context("When is project Aster due?")

        self.assertIn("Change of plans: the project Aster deadline moved to June 5.", documents)
        self.assertNotIn("The deadline for project Aster is May 3.", documents)
        self.assertIn("Project Astra has its deadline on July 9.", documents)

    def test_small_talk_does_not_replace_a_fact(self):
        engine, _, _ = make_engine()
        engine.remember("The deadline for project Aster is May 3.")
        engine.remember("How is project Aster going? Nothing new on the deadline.")
        documents = engine.retrieve_context("When is project Aster due?")
        self.assertIn("The deadline for project Aster is May 3.", documents)

    def test_value_tokens_detect_names_and_numbers(self):
        from memhawk.v3 import value_tokens

        self.assertEqual(
            value_tokens("User: We moved the billing service to ClickHouse on May 3."),
            {"clickhouse", "may", "3"},
        )
        self.assertEqual(value_tokens("User: How is it going overall?"), set())

    def test_unrelated_question_is_rejected(self):
        engine, _, _ = make_engine()
        engine.remember("We use PostgreSQL as our database.")
        self.assertEqual(engine.retrieve_context("What is my favorite color?"), [])

    def test_one_embedding_request_per_turn_with_two_queries(self):
        engine, embeddings, _ = make_engine()
        engine.remember("We use PostgreSQL as our database.")
        embeddings.calls.clear()
        history = [
            {"role": "user", "content": "Let's talk about the database."},
            {"role": "assistant", "content": "Sure."},
        ]
        messages, _ = engine.run_with_history("Which one did we pick?", history)

        self.assertEqual(len(embeddings.calls), 1)
        self.assertEqual(len(embeddings.calls[0]), 2)
        self.assertIn("PostgreSQL", messages[0]["content"])

    def test_archived_pairs_are_indexed_lexically_once(self):
        engine, embeddings, collection = make_engine(max_live_user_turns=1)
        history = [
            {"role": "user", "content": "Our database is PostgreSQL."},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": "Our database is PostgreSQL."},
            {"role": "assistant", "content": "Noted."},
        ]
        engine.save_history(history)
        self.assertEqual(collection.count(), 1)
        self.assertEqual(engine.lexical.count("test"), 1)

    def test_lexical_index_is_rebuilt_from_existing_collection(self):
        engine, _, collection = make_engine()
        engine.remember("We use PostgreSQL as our database.")
        rebuilt, _, _ = make_engine(collection=collection)
        self.assertEqual(rebuilt.lexical.count("test"), 1)

    def test_tokenize_drops_stopwords_in_both_languages(self):
        self.assertEqual(tokenize("Wann ist die Abgabe für Aster?"), ["abgabe", "aster"])
        self.assertEqual(tokenize("When is the deadline for Aster?"), ["deadline", "aster"])


if __name__ == "__main__":
    unittest.main()
