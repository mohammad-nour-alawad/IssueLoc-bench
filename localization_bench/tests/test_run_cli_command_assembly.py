from __future__ import annotations

import unittest
from unittest.mock import patch

from localization_bench.common import DEFAULT_AGENT_WORKERS
from localization_bench.run_cli import build_parser
from localization_bench.run_cli.commands_agent import run_mini_agent_split


class RunCliCommandAssemblyTests(unittest.TestCase):
    def test_run_mini_agent_defaults_to_research_worker_count(self) -> None:
        args = build_parser().parse_args(["run-mini-agent"])

        self.assertEqual(DEFAULT_AGENT_WORKERS, 20)
        self.assertEqual(args.workers, DEFAULT_AGENT_WORKERS)

    @patch("localization_bench.run_cli.commands_agent.run_command", return_value=0)
    def test_run_mini_agent_split_builds_expected_flags(self, run_command_mock) -> None:
        rc = run_mini_agent_split(
            split="test",
            dataset_root="/data",
            transformed_dataset_root="/xform",
            manifest_root="/manifest",
            runs_base="/out/runs",
            mini_cmd_template='mini -t "{q_agent_prompt}"',
            timeout=42,
            workers=3,
            limit=7,
            resume=True,
            keep_workdir=True,
            workspace_root="/workspaces",
            sandbox_mode="docker",
            sandbox_image="sandbox:image",
            sandbox_auto_build_image=False,
            sandbox_dockerfile="sandbox.Dockerfile",
            sandbox_build_context=".",
            sandbox_network="bridge",
            sandbox_cpus="2",
            sandbox_memory="4g",
            sandbox_pids_limit="512",
            sandbox_user="1000:1000",
            sandbox_read_only_root=True,
            sandbox_container_workspace="/sandbox/workspace",
            sandbox_container_out="/sandbox/out",
            sandbox_container_task_file="/sandbox/task/task.jsonl",
            sandbox_host_path_map="/work=/host/work",
            sandbox_extra_env="OPENAI_API_KEY",
        )
        self.assertEqual(rc, 0)
        run_command_mock.assert_called_once()

        cmd = run_command_mock.call_args[0][0]
        cmd_text = " ".join(cmd)
        self.assertIn("--task-file /manifest/tasks/test.jsonl", cmd_text)
        self.assertIn("--runs-dir /out/runs/test", cmd_text)
        self.assertIn("--timeout 42", cmd_text)
        self.assertIn("--workers 3", cmd_text)
        self.assertIn("--limit 7", cmd_text)
        self.assertIn("--resume", cmd_text)
        self.assertIn("--keep-workdir", cmd_text)
        self.assertIn("--workspace-root /workspaces", cmd_text)
        self.assertIn("--sandbox-mode docker", cmd_text)
        self.assertIn("--sandbox-image sandbox:image", cmd_text)
        self.assertIn("--no-sandbox-auto-build-image", cmd_text)
        self.assertIn("--sandbox-host-path-map /work=/host/work", cmd_text)
        self.assertIn("--sandbox-extra-env OPENAI_API_KEY", cmd_text)


if __name__ == "__main__":
    unittest.main()
