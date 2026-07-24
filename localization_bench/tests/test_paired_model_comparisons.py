from __future__ import annotations

import unittest

from localization_bench.localization_eval.evaluator import evaluate_localization
from localization_bench.localization_eval.metrics import gold_file_recall_at_k
from localization_bench.stats.runs_stats.paired_model_comparisons import (
    InstanceRecord,
    analyze_comparison,
    build_instance_records,
    exact_mcnemar,
    paired_bootstrap_ci,
    repository_clustered_bootstrap_ci,
)


class PairedModelComparisonTests(unittest.TestCase):
    def test_per_instance_metrics_reproduce_evaluator_macro_definitions(self) -> None:
        labels = {
            ("owner__repo__pr1__aaa", None): {
                "instance_id": "owner__repo__pr1__aaa",
                "repo": "owner/repo",
                "gold_files": ["src/a.py", "README.md"],
            },
            ("owner__repo__pr2__bbb", None): {
                "instance_id": "owner__repo__pr2__bbb",
                "repo": "owner/repo",
                "gold_files": ["src/b.py"],
            },
        }
        predictions = [
            {
                "instance_id": "owner__repo__pr1__aaa",
                "predicted_files": ["README.md", "src/a.py", "src/no.py"],
                "elapsed_sec": 10,
                "usage": {
                    "agent_steps": 2,
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "total_tokens": 120,
                },
            },
            {
                "instance_id": "owner__repo__pr2__bbb",
                "predicted_files": [],
                "elapsed_sec": 20,
                "usage": {
                    "agent_steps": 4,
                    "input_tokens": 200,
                    "output_tokens": 40,
                    "total_tokens": 240,
                },
            },
        ]

        aggregate = evaluate_localization(
            labels,
            predictions,
            ignore_md_changes=True,
        )
        records = build_instance_records(
            labels,
            predictions,
            ignore_md_changes=True,
        )

        def mean(metric: str) -> float:
            values = [record.metrics[metric] for record in records.values()]
            return sum(float(value) for value in values if value is not None) / len(values)

        self.assertAlmostEqual(mean("hit_at_1"), aggregate["hit_at_1"])
        self.assertAlmostEqual(mean("hit_at_3"), aggregate["hit_at_3"])
        self.assertAlmostEqual(mean("hit_at_5"), aggregate["hit_at_5"])
        self.assertAlmostEqual(mean("recall_at_3"), aggregate["recall_at_3"])
        self.assertAlmostEqual(mean("mrr"), aggregate["mrr"])
        self.assertAlmostEqual(mean("f1"), aggregate["f1"])
        self.assertAlmostEqual(mean("exact_match"), aggregate["exact_match"])
        self.assertAlmostEqual(mean("agent_time_sec"), aggregate["avg_elapsed_sec"])
        self.assertAlmostEqual(mean("agent_steps"), aggregate["avg_agent_steps"])
        self.assertAlmostEqual(
            mean("agent_time_per_step_sec"),
            aggregate["avg_elapsed_sec_per_agent_step"],
        )
        self.assertAlmostEqual(mean("total_tokens"), aggregate["avg_total_tokens"])
        self.assertAlmostEqual(
            mean("total_tokens_per_step"),
            aggregate["avg_total_tokens_per_agent_step"],
        )

    def test_gold_file_recall_at_k_measures_fraction_of_gold_covered(self) -> None:
        self.assertAlmostEqual(
            2.0 / 3.0,
            gold_file_recall_at_k(
                ["src/a.py", "src/no.py", "src/b.py", "src/c.py"],
                ["src/a.py", "src/b.py", "src/c.py"],
                3,
            ),
        )
        self.assertEqual(0.0, gold_file_recall_at_k(["src/a.py"], [], 3))
        self.assertEqual(0.0, gold_file_recall_at_k(["src/a.py"], ["src/a.py"], 0))

    def test_paired_bootstrap_is_seeded_and_preserves_constant_difference(self) -> None:
        first = paired_bootstrap_ci([0.25, 0.25, 0.25], samples=500, seed=19)
        second = paired_bootstrap_ci([0.25, 0.25, 0.25], samples=500, seed=19)
        self.assertEqual(first, second)
        self.assertEqual((0.25, 0.25), first)

    def test_repository_clustered_bootstrap_is_seeded(self) -> None:
        first = repository_clustered_bootstrap_ci(
            [1.0, 1.0, -1.0],
            ["large", "large", "small"],
            samples=500,
            seed=23,
        )
        second = repository_clustered_bootstrap_ci(
            [1.0, 1.0, -1.0],
            ["large", "large", "small"],
            samples=500,
            seed=23,
        )
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], 0.0)
        self.assertGreaterEqual(first[1], 0.0)

    def test_exact_mcnemar_uses_two_sided_binomial_probability(self) -> None:
        explorer = [1.0, 1.0, 1.0, 0.0]
        reference = [0.0, 0.0, 0.0, 0.0]
        explorer_only, reference_only, p_value = exact_mcnemar(explorer, reference)
        self.assertEqual(3, explorer_only)
        self.assertEqual(0, reference_only)
        self.assertAlmostEqual(0.25, p_value)

    def test_analysis_uses_pairwise_complete_values_and_explorer_minus_reference(self) -> None:
        keys = [("one", None), ("two", None), ("three", None)]

        def record(
            key: tuple[str, None],
            repo: str,
            hit3: float,
            elapsed: float | None,
        ) -> InstanceRecord:
            metrics = {
                "hit_at_1": hit3,
                "hit_at_3": hit3,
                "hit_at_5": hit3,
                "recall_at_3": hit3,
                "mrr": hit3,
                "f1": hit3,
                "exact_match": hit3,
                "agent_time_sec": elapsed,
                "agent_steps": elapsed,
                "agent_time_per_step_sec": elapsed,
                "input_tokens": elapsed,
                "output_tokens": elapsed,
                "total_tokens": elapsed,
                "total_tokens_per_step": elapsed,
            }
            return InstanceRecord(key=key, repository=repo, metrics=metrics)

        explorer = {
            keys[0]: record(keys[0], "r1", 1.0, 10.0),
            keys[1]: record(keys[1], "r1", 0.0, None),
            keys[2]: record(keys[2], "r2", 1.0, 30.0),
        }
        reference = {
            keys[0]: record(keys[0], "r1", 0.0, 20.0),
            keys[1]: record(keys[1], "r1", 1.0, 20.0),
            keys[2]: record(keys[2], "r2", 1.0, 40.0),
        }
        results = analyze_comparison(
            arm="test",
            explorer_model="qwen3-4b-instruct-2507",
            reference_model="glm47",
            explorer_records=explorer,
            reference_records=reference,
            samples=200,
            alpha=0.05,
            seed=7,
        )
        by_metric = {result.metric: result for result in results}
        self.assertAlmostEqual(0.0, by_metric["hit_at_3"].difference)
        self.assertEqual(3, by_metric["hit_at_3"].n_pairs)
        self.assertAlmostEqual(-10.0, by_metric["agent_time_sec"].difference)
        self.assertEqual(2, by_metric["agent_time_sec"].n_pairs)


if __name__ == "__main__":
    unittest.main()
