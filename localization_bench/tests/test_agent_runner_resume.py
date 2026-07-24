from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from localization_bench.runners.agent_runner.cli import prepare_resume


class AgentRunnerResumeTests(unittest.TestCase):
    def test_resume_recovers_results_missing_from_jsonl_and_reruns_invalid_results(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_path = root / "run.jsonl"
            runs_dir = root / "runs"
            tasks = [
                {"instance_id": "done", "variant_id": None},
                {"instance_id": "recover", "variant_id": None},
                {"instance_id": "corrupt", "variant_id": None},
                {"instance_id": "missing", "variant_id": None},
            ]

            out_path.write_text(
                json.dumps({"instance_id": "done", "variant_id": None, "status": "ok"}) + "\n",
                encoding="utf-8",
            )
            recover_dir = runs_dir / "recover"
            recover_dir.mkdir(parents=True)
            (recover_dir / "result.json").write_text(
                json.dumps({"instance_id": "recover", "variant_id": None, "status": "ok"}),
                encoding="utf-8",
            )
            corrupt_dir = runs_dir / "corrupt"
            corrupt_dir.mkdir(parents=True)
            (corrupt_dir / "result.json").write_text("{", encoding="utf-8")

            pending, recovered, write_mode = prepare_resume(
                tasks,
                out_path=out_path,
                runs_dir=runs_dir,
            )

            self.assertEqual([task["instance_id"] for task in pending], ["corrupt", "missing"])
            self.assertEqual([result["instance_id"] for result in recovered], ["recover"])
            self.assertEqual(write_mode, "a")

    def test_resume_with_all_rows_complete_does_not_truncate_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_path = root / "run.jsonl"
            row = {"instance_id": "done", "variant_id": None, "status": "ok"}
            original = json.dumps(row) + "\n"
            out_path.write_text(original, encoding="utf-8")

            pending, recovered, write_mode = prepare_resume(
                [row],
                out_path=out_path,
                runs_dir=root / "runs",
            )

            self.assertEqual(pending, [])
            self.assertEqual(recovered, [])
            self.assertEqual(write_mode, "a")
            self.assertEqual(out_path.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
