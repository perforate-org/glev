import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import evaluate
import features
import generate
import reranker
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

    def test_template_variants_are_split_disjoint(self):
        variants = {}
        for row in self.examples:
            if row.get("oos"):
                self.assertEqual(row["template_variant"], -1)
                continue
            variants.setdefault(row["split"], set()).add(row["template_variant"])
        self.assertEqual(variants["train"], {0})
        self.assertEqual(variants["dev"], {1})
        self.assertEqual(variants["test"], {2})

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


class FeatureTests(unittest.TestCase):
    def context(self):
        return RoutingContext(
            GraphSchema((LabelSpec("Film", (("title", "string"), ("year", "int"))),)),
            (
                OperationCard(
                    "films-by-year-and-category",
                    "List films whose release year is inside a range and whose category matches.",
                    (ParameterSpec("year_from", "int"), ParameterSpec("year_to", "int")),
                ),
                OperationCard(
                    "search-films",
                    "Full-text search over films by their text or description.",
                    (ParameterSpec("text", "string"),),
                ),
            ),
        )

    def test_schema_conditioned_features_are_deterministic_and_schema_free_is_narrower(self):
        question = "List films released from 1990 through 1995 in the drama category."
        ids, vectors = features.context_features(question, self.context(), "schema_conditioned")
        again_ids, again = features.context_features(question, self.context(), "schema_conditioned")
        self.assertEqual(ids, again_ids)
        self.assertEqual(vectors, again)
        _, free = features.context_features(question, self.context(), "schema_free")
        self.assertEqual(len(vectors[0]), len(features.FEATURE_NAMES))
        self.assertEqual(len(free[0]), len(features.SCHEMA_FREE_NAMES))
        self.assertLess(len(free[0]), len(vectors[0]))

    def test_feature_cues_separate_range_from_text_search(self):
        context = self.context()
        _, range_vectors = features.context_features(
            "List films released from 1990 through 1995 in the drama category.", context
        )
        _, text_vectors = features.context_features("Find films about time travel.", context)
        names = list(features.FEATURE_NAMES)
        range_index = names.index("year_interaction")
        search_index = names.index("shape_match_search")
        self.assertGreater(range_vectors[0][range_index], text_vectors[0][range_index])
        self.assertGreater(text_vectors[1][search_index], range_vectors[1][search_index])


class SlotExtractionTests(unittest.TestCase):
    def test_numbers_text_and_fail_closed(self):
        from context import OperationCard, ParameterSpec
        from slots import extract_slots
        card = OperationCard(
            "films-by-year-and-category",
            "List films whose year is in a range and whose genre matches.",
            (
                ParameterSpec("year_from", "int"),
                ParameterSpec("year_to", "int"),
                ParameterSpec("genre", "string"),
            ),
        )
        extraction = extract_slots(
            "1990年代のSF映画を教えて", card
        )
        self.assertEqual(extraction.values["year_from"].value, 1990)
        self.assertEqual(extraction.values["year_to"].value, 1999)
        self.assertEqual(extraction.values["genre"].value, "SF")
        self.assertTrue(extraction.complete)
        missing = extract_slots("最近の映画を教えて", card)
        self.assertFalse(missing.complete)
        self.assertTrue(missing.missing)

    def test_demo_annotations_meet_the_slot_gate(self):
        import json
        from pathlib import Path
        from real_catalogs import CATALOGS
        import slot_eval
        annotations = []
        for line in (Path(__file__).parent / "demo_slot_annotations.jsonl").read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            row = json.loads(line)
            row["context"] = CATALOGS[row["catalog"]].to_dict()
            annotations.append(row)
        report = slot_eval.evaluate(annotations)
        self.assertGreaterEqual(report["exact"], 0.70)
        self.assertGreaterEqual(report["complete"], 0.90)


class ScaleTests(unittest.TestCase):
    def test_expanded_catalogs_are_valid_and_bounded(self):
        from context import RoutingContext
        import scale_eval
        row = next(row for row in generate.generate_examples(seed=7, per_op=1) if row["split"] == "test")
        context = RoutingContext.from_dict(row["context"])
        for mode in ("mix", "clone"):
            expanded = scale_eval.expand(context, 10, mode, 0)
            self.assertEqual(len(expanded.operations), 10)
            self.assertEqual(len({card.id for card in expanded.operations}), 10)


class RealCatalogTests(unittest.TestCase):
    def test_real_catalog_contexts_validate(self):
        from real_catalogs import CATALOGS
        self.assertEqual(set(CATALOGS), {"movie", "knowledge"})
        for context in CATALOGS.values():
            self.assertTrue(context.operations)

    def test_strong_oos_rule(self):
        from abstain_gate import rule_abstain
        self.assertTrue(rule_abstain("Delete the Vector search document."))
        self.assertTrue(rule_abstain("What is 2 + 2 times 10?"))
        self.assertTrue(rule_abstain("今日の天気は？"))
        self.assertFalse(rule_abstain(
            "Under Platform permissions, show documents similar to Vector search."))
        self.assertFalse(rule_abstain("1990年代のSF映画を教えて"))
        self.assertFalse(rule_abstain(
            "I need the papers downstream of Introduction to graph databases by citation."))


class RerankerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = generate.generate_examples(seed=7, per_op=2)
        cls.train_rows = [row for row in cls.rows if row["split"] == "train"]

    def test_training_is_deterministic(self):
        for mode in ("schema_free", "schema_conditioned"):
            first = reranker.train(reranker.build_dataset(self.train_rows, mode), mode, 7, 50)
            second = reranker.train(reranker.build_dataset(self.train_rows, mode), mode, 7, 50)
            self.assertEqual(first, second)

    def test_schema_conditioning_beats_lexical_on_held_out_schemas(self):
        lexical = evaluate.metrics(
            [row for row in self.rows if row["split"] == "test"], include_id=True
        )
        report = {}
        for mode in ("schema_free", "schema_conditioned"):
            weights = reranker.train(
                reranker.build_dataset(self.train_rows, mode), mode, 7, 300
            )
            report[mode] = reranker.evaluate_mode(self.rows, mode, weights)
        self.assertGreater(report["schema_conditioned"]["test"]["top1"], lexical["top1"])
        self.assertGreater(
            report["schema_conditioned"]["test"]["top1"],
            report["schema_free"]["test"]["top1"],
        )
        self.assertGreater(report["schema_conditioned"]["test"]["oos_abstain"], 0.9)



    def test_holdout_is_disjoint_and_test_only(self) -> None:
        from gate import load_gate
        gate = load_gate()
        holdout = load_gate(Path(__file__).parent / "real_paraphrase_holdout.jsonl")
        self.assertEqual(len(holdout), 28)
        self.assertTrue(all(row["split"] == "real_test" for row in holdout))
        self.assertTrue({row["question"] for row in holdout}.isdisjoint(
            {row["question"] for row in gate}
        ))
        self.assertEqual({row["domain"] for row in holdout}, {"legal", "travel"})

    def test_japanese_cues_select_the_right_shape(self) -> None:
        from gate import load_gate
        gate = [row for row in load_gate() if row["domain"] == "legal"]
        context = RoutingContext.from_dict(gate[0]["context"])
        ids, vectors = features.context_features(
            "1980年代以降の刑事事件の判例を探したい。", context
        )
        names = list(features.FEATURE_NAMES)
        filter_index = names.index("shape_match_filter")
        search_index = names.index("shape_match_search")
        filter_card = ids.index("cases-by-year-and-category")
        search_card = ids.index("search-cases")
        self.assertGreater(vectors[filter_card][filter_index], vectors[search_card][filter_index])
        _, similar_vectors = features.context_features(
            "Brown v. Board に近い事件をもう少し見たい。", context
        )
        similar_index = names.index("shape_match_similar")
        self.assertGreater(
            similar_vectors[ids.index("similar-cases")][similar_index],
            similar_vectors[ids.index("common-judges")][similar_index],
        )

    def test_real_paraphrase_gate_is_independent_of_templates(self) -> None:
        from gate import load_gate
        from generate import generate_examples

        gate = load_gate()
        self.assertEqual(len(gate), 88)
        self.assertEqual(len({row["domain"] for row in gate}), 4)
        self.assertEqual(sum(row["split"] == "real_dev" for row in gate), 44)
        self.assertEqual(sum(row["split"] == "real_test" for row in gate), 44)
        synthetic = {row["question"] for row in generate_examples(seed=7)}
        self.assertTrue({row["question"] for row in gate}.isdisjoint(synthetic))
        for row in gate:
            self.assertIn(row["expected_op"], [card["id"] for card in row["context"]["operations"]] + ["none-of-these"])
            self.assertIn(row["lang"], {"en", "ja"})

if __name__ == "__main__":
    unittest.main()
