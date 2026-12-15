import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import deps  # noqa: E402
import setup_install as si  # noqa: E402

FAKE_PYTHON = "/fake/python"


class FakeMachine:
    """A stateful stand-in for the real machine. It records every command and never runs one."""

    def __init__(self, os_name="Darwin", apple=True, tools=(), modules=(), docker_starts_after=None,
                 pip_fails=False, winget_installs=True):
        self.system = {"os": os_name, "apple_silicon": apple}
        self.tools = set(tools)
        self.modules = set(modules)
        self.docker_running = False
        self.start_after = docker_starts_after
        self.pending = None
        self.pip_fails = pip_fails
        self.winget_installs = winget_installs
        self.calls = []
        self.clock = 0.0
        self.statuses_during_sleep = []

    def find(self, name):
        return "/fake/bin/" + name if name in self.tools else None

    def has_module(self, name):
        return name in self.modules

    def probe(self, argv, timeout):
        self.calls.append(("probe", list(argv)))
        if self.pending is not None:
            self.pending -= 1
            if self.pending <= 0:
                self.docker_running = True
                self.pending = None
        return 0 if self.docker_running and "docker" in self.tools else 1

    def execute(self, argv, log):
        self.calls.append(("exec", list(argv)))
        if argv[0] == FAKE_PYTHON:
            if self.pip_fails:
                log("ERROR: fake pip failure")
                return 1
            for dep in deps.REGISTRY.values():
                if dep.pip_spec and dep.pip_spec == argv[-1]:
                    self.modules.update(dep.modules)
            if argv[-1].startswith("mini-swe-agent"):
                self.tools.add("mini-extra")
            log("Successfully installed " + argv[-1])
            return 0
        if os.path.basename(argv[0]) == "brew":
            self.tools.add("docker")
            return 0
        if os.path.basename(argv[0]) == "winget":
            if self.winget_installs:
                self.tools.add("docker")
            return 0
        if tuple(argv) == deps.OPEN_DOCKER:
            self.pending = self.start_after
            return 0
        return 127

    def refresh(self):
        self.calls.append(("refresh", []))

    def now(self):
        return self.clock

    def sleep(self, seconds):
        self.clock += seconds
        self.statuses_during_sleep.extend(job["status"] for job in deps.JOBS.values())

    def env(self):
        return deps.Env(system=self.system, python=FAKE_PYTHON, find=self.find, has_module=self.has_module,
                        probe=self.probe, execute=self.execute, refresh=self.refresh, now=self.now, sleep=self.sleep)

    def executed(self):
        return [argv for kind, argv in self.calls if kind == "exec"]


class DepsCase(unittest.TestCase):
    def setUp(self):
        # Safety net: no test may start a real process, even by accident.
        for target in ("subprocess.Popen", "subprocess.run"):
            patcher = mock.patch(target, side_effect=AssertionError("a test tried to start a real process"))
            patcher.start()
            self.addCleanup(patcher.stop)
        deps.clear_cache()
        with deps.LOCK:
            deps.JOBS.clear()
        self.addCleanup(deps.clear_cache)

    def use(self, machine):
        """Route the module's real-machine factory and background threads to a fake machine, run synchronously."""
        self.machine = machine
        for name, value in (("make_env", lambda: machine.env()), ("_spawn", lambda target, args: target(*args))):
            patcher = mock.patch.object(deps, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        return machine


def mac_with_brew(**kwargs):
    return FakeMachine(os_name="Darwin", apple=True, tools={"brew"}, **kwargs)


class PlanTests(DepsCase):
    def plan(self, dep_id, machine):
        return deps.REGISTRY[dep_id].plan(machine.env())

    def test_docker_macos_with_brew_plans_cask_install(self):
        machine = mac_with_brew()
        plan = self.plan("docker", machine)
        self.assertTrue(plan.auto)
        self.assertEqual(plan.commands, [["/fake/bin/brew", "install", "--cask", "docker"]])
        self.assertEqual(plan.url, deps.MAC_DOCKER_URL)

    def test_docker_macos_without_brew_is_manual(self):
        plan = self.plan("docker", FakeMachine(os_name="Darwin", apple=True))
        self.assertFalse(plan.auto)
        self.assertEqual(plan.commands, [])
        self.assertIn(deps.MAC_DOCKER_URL, plan.manual)

    def test_docker_windows_with_winget_flags_admin_and_reboot(self):
        plan = self.plan("docker", FakeMachine(os_name="Windows", apple=False, tools={"winget"}))
        self.assertTrue(plan.auto)
        self.assertEqual(plan.commands, [["/fake/bin/winget", "install", "-e", "--id", "Docker.DockerDesktop",
                                          "--accept-package-agreements", "--accept-source-agreements"]])
        self.assertTrue(plan.admin_prompt)
        self.assertTrue(plan.reboot)

    def test_docker_windows_without_winget_is_manual(self):
        plan = self.plan("docker", FakeMachine(os_name="Windows", apple=False))
        self.assertFalse(plan.auto)
        self.assertIn(deps.WIN_DOCKER_URL, plan.manual)

    def test_docker_linux_is_manual_even_with_brew(self):
        plan = self.plan("docker", FakeMachine(os_name="Linux", apple=False, tools={"brew"}))
        self.assertFalse(plan.auto)
        self.assertEqual(plan.commands, [])
        self.assertIn(deps.LINUX_DOCKER_URL, plan.manual)
        self.assertNotIn("sudo", " ".join(plan.steps))

    def test_daemon_macos_plans_open_and_waits(self):
        machine = FakeMachine(os_name="Darwin", apple=True, tools={"docker"})
        plan = self.plan("docker_daemon", machine)
        self.assertTrue(plan.auto)
        self.assertEqual(plan.commands, [["/usr/bin/open", "-a", "Docker"]])
        self.assertTrue(plan.wait_docker)

    def test_daemon_macos_without_docker_or_brew_is_manual(self):
        plan = self.plan("docker_daemon", FakeMachine(os_name="Darwin", apple=True))
        self.assertFalse(plan.auto)
        self.assertEqual(plan.commands, [])

    def test_daemon_windows_and_linux_are_manual(self):
        for os_name, url in (("Windows", deps.WIN_DOCKER_URL), ("Linux", deps.LINUX_DOCKER_URL)):
            plan = self.plan("docker_daemon", FakeMachine(os_name=os_name, apple=False, tools={"docker", "winget"}))
            self.assertFalse(plan.auto, os_name)
            self.assertEqual(plan.commands, [], os_name)
            self.assertEqual(plan.url, url, os_name)

    def test_mlx_needs_apple_silicon(self):
        plan = self.plan("mlx_lm", FakeMachine(os_name="Linux", apple=False, tools={"brew"}))
        self.assertFalse(plan.auto)
        self.assertEqual(plan.commands, [])
        self.assertIn("Apple silicon", plan.manual)

    def test_mlx_on_apple_silicon_uses_sys_executable_and_exact_spec(self):
        plan = self.plan("mlx_lm", FakeMachine(os_name="Darwin", apple=True))
        self.assertTrue(plan.auto)
        self.assertEqual(plan.commands, [[FAKE_PYTHON, "-m", "pip", "install", "mlx-lm[train]>=0.25,<1"]])

    def test_pip_plans_are_argument_lists_never_shell(self):
        machine = FakeMachine(os_name="Linux", apple=False)
        for dep in deps.REGISTRY.values():
            for argv in dep.plan(machine.env()).commands:
                self.assertIsInstance(argv, list, dep.id)
                self.assertTrue(all(isinstance(part, str) for part in argv), dep.id)
                self.assertNotIn("sh", argv[0].rsplit("/", 1)[-1], dep.id)
                self.assertNotIn("-c", argv, dep.id)

    def test_pinned_specs_match_requirements_and_setup_install(self):
        lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        self.assertIn("datasets>=3,<5", lines)
        self.assertNotIn("mini-swe-agent>=2,<3", lines)
        self.assertNotIn("swebench>=2,<5", lines)
        self.assertEqual(deps.REGISTRY["mlx_lm"].pip_spec, si.MLX_SPEC)

    def test_humaneval_needs_only_the_standard_dataset_dependency(self):
        result = deps.check("humaneval", FakeMachine(os_name="Darwin", apple=True).env())
        self.assertEqual([item["id"] for item in result["missing"]], ["datasets"])


class CheckTests(DepsCase):
    def test_swebench_on_mac_with_brew_reports_everything_missing(self):
        result = deps.check("swebench", mac_with_brew().env())
        self.assertFalse(result["ready"])
        self.assertEqual([m["id"] for m in result["missing"]], ["docker", "docker_daemon", "minisweagent", "swebench"])
        by_id = {m["id"]: m for m in result["missing"]}
        self.assertTrue(by_id["docker"]["auto"])
        self.assertTrue(by_id["docker_daemon"]["auto"])

    def test_swebench_ready_when_everything_present(self):
        machine = FakeMachine(os_name="Darwin", apple=True, tools={"docker", "mini-extra", "brew"},
                              modules={"minisweagent", "swebench"}, docker_starts_after=None)
        machine.docker_running = True
        result = deps.check("swebench", machine.env())
        self.assertTrue(result["ready"])
        self.assertEqual(result["missing"], [])

    def test_swebench_only_daemon_missing_when_docker_installed(self):
        machine = FakeMachine(os_name="Darwin", apple=True, tools={"docker", "mini-extra"}, modules={"minisweagent", "swebench"})
        result = deps.check("swebench", machine.env())
        self.assertEqual([m["id"] for m in result["missing"]], ["docker_daemon"])
        self.assertTrue(result["missing"][0]["auto"])

    def test_daemon_probe_uses_resolved_docker_path(self):
        machine = FakeMachine(os_name="Darwin", apple=True, tools={"docker"})
        deps.check("swebench", machine.env())
        probes = [argv for kind, argv in machine.calls if kind == "probe"]
        self.assertTrue(probes)
        self.assertEqual(probes[0][0], "/fake/bin/docker")
        self.assertEqual(probes[0][1:], list(deps.DOCKER_INFO))

    def test_mini_extra_binary_is_required_for_minisweagent(self):
        machine = FakeMachine(os_name="Linux", apple=False, modules={"minisweagent"})
        result = deps.check("swebench", machine.env())
        self.assertIn("minisweagent", [m["id"] for m in result["missing"]])

    def test_mlx_training_on_linux_is_manual_only(self):
        result = deps.check("mlx_training", FakeMachine(os_name="Linux", apple=False).env())
        self.assertFalse(result["ready"])
        item = result["missing"][0]
        self.assertEqual(item["id"], "mlx_lm")
        self.assertFalse(item["auto"])
        self.assertIn("Apple silicon", item["manual"])

    def test_mlx_vision_and_transformers_feature_members(self):
        vision = deps.check("mlx_vision", FakeMachine(os_name="Darwin", apple=True).env())
        self.assertEqual([m["id"] for m in vision["missing"]], ["mlx_vlm"])
        transformers = deps.check("transformers", FakeMachine(os_name="Linux", apple=False).env())
        self.assertEqual([m["id"] for m in transformers["missing"]], ["torch", "transformers"])
        transformer_training = deps.check("transformers_training", FakeMachine(os_name="Linux", apple=False).env())
        self.assertEqual([m["id"] for m in transformer_training["missing"]], ["torch", "transformers", "datasets", "peft"])
        transformer_vision = deps.check("transformers_vision", FakeMachine(os_name="Linux", apple=False).env())
        self.assertEqual([m["id"] for m in transformer_vision["missing"]], ["torch", "transformers", "pillow"])
        self.assertTrue(all(m["auto"] for m in transformers["missing"]))

    def test_missing_items_have_the_contract_keys(self):
        result = deps.check("swebench", mac_with_brew().env())
        for item in result["missing"]:
            for key in ("id", "label", "kind", "auto", "approval", "steps", "manual", "url"):
                self.assertIn(key, item)
            self.assertIs(item["approval"], True)
            self.assertIsInstance(item["steps"], list)

    def test_unknown_feature_is_rejected(self):
        with self.assertRaises(ValueError):
            deps.check("nope", FakeMachine().env())

    def test_check_is_cached_for_about_ten_seconds(self):
        machine = FakeMachine(os_name="Darwin", apple=True)
        clock = [100.0]
        calls = []

        def factory():
            calls.append(1)
            return machine.env()

        with mock.patch.object(deps, "make_env", factory), mock.patch.object(deps, "_clock", lambda: clock[0]):
            deps.check("mlx_training")
            deps.check("mlx_training")
            self.assertEqual(len(calls), 1)
            clock[0] += 11
            deps.check("mlx_training")
            self.assertEqual(len(calls), 2)

    def test_cached_result_is_a_copy(self):
        machine = FakeMachine(os_name="Darwin", apple=True)
        with mock.patch.object(deps, "make_env", lambda: machine.env()):
            first = deps.check("mlx_training")
            first["missing"].clear()
            second = deps.check("mlx_training")
        self.assertEqual(len(second["missing"]), 1)


class InstallFlowTests(DepsCase):
    def test_manual_only_dependency_runs_nothing(self):
        machine = self.use(FakeMachine(os_name="Linux", apple=False))
        job_id = deps.start_job(["docker"])
        job = deps.JOBS[job_id]
        self.assertEqual(job["status"], "completed")
        self.assertFalse(job["ready"])
        self.assertEqual(len(job["manual"]), 1)
        self.assertEqual(job["manual"][0]["id"], "docker")
        self.assertEqual(machine.executed(), [])

    def test_approved_pip_install_uses_sys_executable(self):
        machine = self.use(FakeMachine(os_name="Linux", apple=False))
        job_id = deps.start_job(["minisweagent"])
        job = deps.JOBS[job_id]
        self.assertEqual(machine.executed(), [[FAKE_PYTHON, "-m", "pip", "install", "mini-swe-agent>=2,<3"]])
        self.assertEqual(job["status"], "completed")
        self.assertTrue(job["ready"])

    def test_mac_docker_path_installs_starts_and_waits_for_daemon(self):
        machine = self.use(mac_with_brew(docker_starts_after=2))
        job_id = deps.start_job(["docker", "docker_daemon", "minisweagent", "swebench"], "swebench")
        job = deps.JOBS[job_id]
        self.assertEqual(job["status"], "completed", job["error"])
        self.assertTrue(job["ready"])
        self.assertEqual(machine.executed()[0], ["/fake/bin/brew", "install", "--cask", "docker"])
        self.assertEqual(machine.executed()[1], ["/usr/bin/open", "-a", "Docker"])
        self.assertIn("waiting_for_docker", machine.statuses_during_sleep)
        self.assertTrue(any("Docker is running." in line for line in job["logs"]))

    def test_docker_wait_gives_up_after_fifteen_minutes(self):
        machine = self.use(FakeMachine(os_name="Darwin", apple=True, tools={"docker"}, modules={"minisweagent"}, docker_starts_after=None))
        job_id = deps.start_job(["docker_daemon"], "swebench")
        job = deps.JOBS[job_id]
        self.assertEqual(job["status"], "failed")
        self.assertIn("15 minutes", job["error"])
        self.assertFalse(job["ready"])
        self.assertGreaterEqual(machine.clock, deps.DOCKER_WAIT_SECONDS)
        self.assertLess(machine.clock, deps.DOCKER_WAIT_SECONDS + 2 * deps.DOCKER_POLL_SECONDS + 1)

    def test_failed_pip_stops_the_job(self):
        machine = self.use(FakeMachine(os_name="Linux", apple=False, pip_fails=True))
        job_id = deps.start_job(["minisweagent", "swebench"])
        job = deps.JOBS[job_id]
        self.assertEqual(job["status"], "failed")
        self.assertIn("exited with code 1", job["error"])
        self.assertEqual(len(machine.executed()), 1)
        self.assertFalse(job["ready"])

    def test_windows_install_not_visible_yet_becomes_manual_step(self):
        machine = self.use(FakeMachine(os_name="Windows", apple=False, tools={"winget"}, winget_installs=False))
        job_id = deps.start_job(["docker"])
        job = deps.JOBS[job_id]
        self.assertEqual(job["status"], "completed")
        self.assertFalse(job["ready"])
        self.assertEqual([entry["id"] for entry in job["manual"]], ["docker"])
        self.assertEqual(machine.executed()[0][0], "/fake/bin/winget")

    def test_already_ready_dependency_is_skipped(self):
        machine = self.use(FakeMachine(os_name="Darwin", apple=True, tools={"docker"}))
        machine.docker_running = True
        job_id = deps.start_job(["docker"])
        self.assertEqual(machine.executed(), [])
        self.assertTrue(deps.JOBS[job_id]["ready"])

    def test_busy_when_another_install_is_active(self):
        self.use(FakeMachine(os_name="Linux", apple=False))
        deps.JOBS["busy"] = {"job_id": "busy", "status": "running", "ids": [], "logs": [], "manual": []}
        with self.assertRaises(deps.DepsBusy):
            deps.start_job(["minisweagent"])

    def test_finished_jobs_are_trimmed(self):
        for index in range(25):
            deps.JOBS["old%02d" % index] = {"job_id": "old", "status": "completed", "logs": [], "manual": []}
        deps._trim_jobs()
        self.assertEqual(len([j for j in deps.JOBS.values() if j["status"] == "completed"]), deps.JOB_HISTORY)

    def test_job_log_is_capped(self):
        deps.JOBS["log"] = {"logs": []}
        for index in range(250):
            deps._log("log", "line %d %s" % (index, "x" * 1000))
        self.assertEqual(len(deps.JOBS["log"]["logs"]), deps.JOB_LOG_LINES)
        self.assertLessEqual(max(len(line) for line in deps.JOBS["log"]["logs"]), deps.JOB_LINE_CHARS)

    def test_secrets_are_redacted_from_logs(self):
        cleaned = deps._clean("Fetching https://alice:hunter2@example.com/simple token hf_abcdefghijk12345")
        self.assertNotIn("hunter2", cleaned)
        self.assertNotIn("hf_abcdefghijk12345", cleaned)
        self.assertIn("example.com", cleaned)

    def test_whitelist_refuses_anything_else(self):
        env = FakeMachine(os_name="Darwin", apple=True).env()
        allowed = [
            [FAKE_PYTHON, "-m", "pip", "install", "swebench>=2,<5"],
            ["/fake/bin/brew", "install", "--cask", "docker"],
            ["/fake/bin/winget", "install", "-e", "--id", "Docker.DockerDesktop", "--accept-package-agreements", "--accept-source-agreements"],
            ["/usr/bin/open", "-a", "Docker"],
        ]
        refused = [
            [],
            ["sudo", "/fake/bin/brew", "install", "--cask", "docker"],
            ["/bin/sh", "-c", "rm -rf /"],
            [FAKE_PYTHON, "-m", "pip", "install", "evil-package"],
            ["/fake/bin/brew", "install", "--cask", "sudo"],
            ["brew", "install", "--cask", "docker"],
            ["/usr/bin/open", "-a", "Calculator"],
        ]
        for argv in allowed:
            self.assertTrue(deps._allowed_command(argv, env), argv)
        for argv in refused:
            self.assertFalse(deps._allowed_command(argv, env), argv)


class ApiTests(DepsCase):
    def setUp(self):
        super().setUp()
        app = FastAPI(telemetry={"logs": False})
        app.include_router(deps.router)
        self.client = TestClient(app)

    def test_routes_are_registered(self):
        paths = {route.path for route in deps.router.routes}
        self.assertTrue({"/api/deps/check", "/api/deps/install", "/api/deps/jobs/{job_id}"} <= paths)

    def test_check_endpoint_returns_feature_result(self):
        self.use(mac_with_brew())
        response = self.client.get("/api/deps/check", params={"feature": "swebench"})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["feature"], "swebench")
        self.assertFalse(body["ready"])
        self.assertEqual(len(body["missing"]), 4)

    def test_check_endpoint_rejects_unknown_or_missing_feature(self):
        self.use(mac_with_brew())
        self.assertEqual(self.client.get("/api/deps/check", params={"feature": "nope"}).status_code, 400)
        self.assertEqual(self.client.get("/api/deps/check").status_code, 400)

    def test_install_refuses_without_exact_true_approval(self):
        self.use(mac_with_brew())
        bodies = [
            {"ids": ["swebench"]},
            {"ids": ["swebench"], "approved": "true"},
            {"ids": ["swebench"], "approved": 1},
            {"ids": ["swebench"], "approved": False},
            {"ids": ["swebench"], "approved": None},
        ]
        for body in bodies:
            response = self.client.post("/api/deps/install", json=body)
            self.assertEqual(response.status_code, 400, body)
        self.assertEqual(deps.JOBS, {})
        self.assertEqual(self.machine.executed(), [])

    def test_install_refuses_unknown_or_malformed_ids(self):
        self.use(mac_with_brew())
        bodies = [
            {"ids": ["rm -rf /"], "approved": True},
            {"ids": ["docker", "nope"], "approved": True},
            {"ids": [], "approved": True},
            {"ids": "docker", "approved": True},
            {"ids": [{"id": "docker"}], "approved": True},
            {"ids": ["docker"] * 13, "approved": True},
            {"ids": ["docker"], "approved": True, "feature": "nope"},
        ]
        for body in bodies:
            response = self.client.post("/api/deps/install", json=body)
            self.assertEqual(response.status_code, 400, body)
        self.assertEqual(deps.JOBS, {})

    def test_install_for_manual_only_dependency_returns_steps_without_running(self):
        self.use(FakeMachine(os_name="Linux", apple=False))
        response = self.client.post("/api/deps/install", json={"ids": ["docker"], "approved": True})
        self.assertEqual(response.status_code, 202)
        job_id = response.json()["job_id"]
        job = self.client.get("/api/deps/jobs/" + job_id).json()
        self.assertEqual(job["status"], "completed")
        self.assertFalse(job["ready"])
        self.assertEqual(job["manual"][0]["id"], "docker")
        self.assertIn(deps.LINUX_DOCKER_URL, job["manual"][0]["manual"])
        self.assertEqual(self.machine.executed(), [])

    def test_approved_install_completes_and_reports_ready(self):
        self.use(FakeMachine(os_name="Linux", apple=False))
        response = self.client.post("/api/deps/install", json={"ids": ["minisweagent"], "approved": True})
        self.assertEqual(response.status_code, 202)
        job = self.client.get("/api/deps/jobs/" + response.json()["job_id"]).json()
        self.assertEqual(job["status"], "completed")
        self.assertTrue(job["ready"])
        self.assertEqual(self.machine.executed(), [[FAKE_PYTHON, "-m", "pip", "install", "mini-swe-agent>=2,<3"]])

    def test_swebench_feature_flow_end_to_end_with_fakes(self):
        self.use(mac_with_brew(docker_starts_after=2))
        ids = ["docker", "docker_daemon", "minisweagent", "swebench"]
        response = self.client.post("/api/deps/install", json={"ids": ids, "feature": "swebench", "approved": True})
        self.assertEqual(response.status_code, 202)
        job = self.client.get("/api/deps/jobs/" + response.json()["job_id"]).json()
        self.assertEqual(job["status"], "completed")
        self.assertTrue(job["ready"])
        self.assertLessEqual(len(job["logs"]), deps.JOB_LOG_LINES)
        self.assertEqual(self.client.get("/api/deps/check", params={"feature": "swebench"}).json()["ready"], True)

    def test_install_while_busy_returns_409(self):
        self.use(FakeMachine(os_name="Linux", apple=False))
        deps.JOBS["busy"] = {"job_id": "busy", "status": "waiting_for_docker", "ids": [], "logs": [], "manual": []}
        response = self.client.post("/api/deps/install", json={"ids": ["minisweagent"], "approved": True})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.machine.executed(), [])

    def test_unknown_job_is_404(self):
        self.assertEqual(self.client.get("/api/deps/jobs/doesnotexist").status_code, 404)


if __name__ == "__main__":
    unittest.main()
