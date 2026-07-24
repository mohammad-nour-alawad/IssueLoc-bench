from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from localization_bench.runners.agent_runner.models import SandboxConfig, SandboxRunSpec
from localization_bench.runners.agent_runner.sandbox_docker import build_docker_exec_argv, build_sandbox_mounts
from localization_bench.runners.agent_runner.task_runner import format_agent_cmd


class AgentRunnerCommandAssemblyTests(unittest.TestCase):
    def test_format_agent_cmd_substitutes_all_placeholders(self) -> None:
        template = (
            "python tool.py --workspace {workspace} --task {task_file} --instance {instance_id} "
            "--trace {trace_path} --prediction {prediction_path}"
        )
        cmd = format_agent_cmd(
            template,
            workspace=Path("/tmp/workspace"),
            task_path=Path("/tmp/task.jsonl"),
            instance_id="abc-123",
            trace_path=Path("/tmp/trace.json"),
            prediction_path=Path("/tmp/pred.json"),
        )
        self.assertIn("--workspace /tmp/workspace", cmd)
        self.assertIn("--task /tmp/task.jsonl", cmd)
        self.assertIn("--instance abc-123", cmd)
        self.assertIn("--trace /tmp/trace.json", cmd)
        self.assertIn("--prediction /tmp/pred.json", cmd)

    def test_build_docker_exec_argv_filters_env_and_mounts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            workspace = root / "workspace"
            out_dir = root / "out"
            task_file = root / "task.jsonl"
            workspace.mkdir(parents=True)
            out_dir.mkdir(parents=True)
            task_file.write_text("[]\n", encoding="utf-8")

            config = SandboxConfig(
                enabled=True,
                image="dummy:image",
                network="none",
                cpus=2.0,
                memory="1g",
                pids_limit=64,
                user=None,
                read_only_root=True,
                container_workspace="/sandbox/workspace",
                container_out="/sandbox/out",
                container_task_file="/sandbox/task/task.jsonl",
                host_path_map=[],
            )
            mounts = build_sandbox_mounts(
                config=config,
                workspace=workspace,
                out_dir=out_dir,
                task_file=task_file,
            )
            spec = SandboxRunSpec(config=config, mounts=mounts, instance_id="iid-1", stage="localization")

            env = {
                "OPENAI_API_KEY": "dummy-value",
                "PATH": "/usr/bin",
                "UNSAFE_ENV": "blocked",
            }
            argv, container_name = build_docker_exec_argv("echo hi", env, spec)

            joined = " ".join(argv)
            self.assertTrue(container_name.startswith("issuelocbench-localization-iid-1-"))
            self.assertIn("--network none", joined)
            self.assertIn("type=bind,src=", joined)
            self.assertIn("dst=/sandbox/workspace", joined)
            self.assertIn("--read-only", joined)
            self.assertIn("OPENAI_API_KEY=dummy-value", joined)
            self.assertIn("PATH=/usr/bin", joined)
            self.assertNotIn("UNSAFE_ENV=blocked", joined)


if __name__ == "__main__":
    unittest.main()
