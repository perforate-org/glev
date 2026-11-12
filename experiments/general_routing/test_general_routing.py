import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import evaluate
import generate
from context import (
    ContextError,
    EdgeSpec,
    GraphSchema,
    LabelSpec,
    OperationCard,
    ParameterSpec,
    RoutingContext,
)


class ContextTests(unittest.TestCase):
    def test_round_trip_is_byte_identical(self):
        context = RoutingContext(
            GraphSchema(
                (LabelSpec("Film", (("title", "string"), ("year", "int"))),),
                (EdgeSpec("SEQUEL_OF", "Film", "Film"),),
            ),
            (
                OperationCard(
                    "films-by-year",
                    "List films by release year.",
                    (ParameterSpec("year", "int"),),
                    ("title",),
                ),
            ),
        )
        self.assertEqual(RoutingContext.from_json(context.to_json()), context)
        self.assertEqual(context.to_json(), RoutingContext.from_json(context.to_json()).to_json())

    def test_invalid_contexts_fail_closed(self):
        schema = GraphSchema((LabelSpec("Film"),))
        with self.assertRaises(ContextError):
            OperationCard("bad id", "description")
        with self.assertRaises(ContextError):
            OperationCard("film", "")
        with self.assertRaises(ContextError):
            OperationCard("film", "ok", (ParameterSpec("x", "string"), ParameterSpec("x", "int")))
        with self.assertRaises(ContextError):
            GraphSchema((LabelSpec("Film"),), (EdgeSpec("E", "Film", "Missing"),))
        with self.assertRaises(ContextError):
            RoutingContext(schema, ())
        with self.assertRaises(ContextError):
            RoutingContext(
                schema,
                (OperationCard("none-of-these", "abstain collision"),),
            )


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = generate.generate_examples(seed=7, per_op=2)

    def test_deterministic_for_seed(self):
        again = generate.generate_examples(seed=7, per_op=2)
        self.assertEqual(
            json.dumps(self.examples, sort_keys=True),
            json.dumps(again, sort_keys=True),
        )
        other = generate.generate_examples(seed=8, per_op=2)
        self.assertNotEqual(
            json.dumps(self.examples, sort_keys=True),
            json.dumps(other, sort_keys=True),
        )

    def test_domain_split_is_disjoint(self):
        train = {row["domain"] for row in self.examples if row["split"] == "train"}
        dev = {row["domain"] for row in self.examples if row["split"] == "dev"}
        test = {row["domain"] for row in self.examples if row["split"] == "test"}
        self.assertTrue(train and dev and test)
        self.assertFalse(train & dev)
        self.assertFalse(train & test)
        self.assertFalse(dev & test)

    def test_every_example_has_a_valid_context_and_gold_op(self):
        for row in self.examples:
            context = RoutingContext.from_dict(row["context"])
            ids = {card.id for card in context.operations}
            if row.get("oos"):
                self.assertEqual(row["expected_op"], "none-of-these")
            else:
                self.assertIn(row["expected_op"], ids)
                self.assertTrue(row["slots"])
            self.assertIn(row["split"], {"train", "dev", "test"})
            self.assertTrue(row["question"].strip())


class EvaluationTests(unittest.TestCase):
    def context(self):
        return RoutingContext(
            GraphSchema(
                (LabelSpec("Film", (("title", "string"),)),),
            ),
            (
                OperationCard("search-films", "Full-text search over films about a topic."),
                OperationCard("similar-films", "Find films similar to an anchor film."),
                OperationCard("common-people", "Find people in two films."),
            ),
        )

    def test_lexical_ranking_prefers_the_matching_card(self):
        ranked = evaluate.rank("Find films similar to this one", self.context())
        self.assertEqual(ranked[0][0], "similar-films")
        ranked = evaluate.rank("Search films about time travel", self.context())
        self.assertEqual(ranked[0][0], "search-films")
        ranked = evaluate.rank("Which people are in both films", self.context())
        self.assertEqual(ranked[0][0], "common-people")

    def test_abstain_threshold_separates_oos(self):
        rows = [
            {"split": "dev", "oos": False, "domain": "d", "question": "Search films about time travel",
             "expected_op": "search-films", "context": self.context().to_dict()},
            {"split": "dev", "oos": True, "domain": "d", "question": "What is the weather?",
             "expected_op": "none-of-these", "context": self.context().to_dict()},
        ]
        threshold = evaluate.best_threshold(rows, include_id=True)
        self.assertGreater(threshold["threshold"], 0.0)
        self.assertEqual(threshold["in_domain_pass"], 1.0)
        self.assertEqual(threshold["oos_abstain"], 1.0)

    def test_random_control_is_seeded(self):
        rows = [
            {"split": "test", "oos": False, "domain": "d", "question": "q",
             "expected_op": "search-films", "context": self.context().to_dict()},
        ]
        self.assertEqual(evaluate.random_control(rows, 7), evaluate.random_control(rows, 7))


if __name__ == "__main__":
    unittest.main()
