import sys, tempfile, unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import setup_avatar as av
import setup_install as si

MAC = {"os": "Darwin", "apple_silicon": True}
LINUX = {"os": "Linux", "apple_silicon": False}
WIN = {"os": "Windows", "apple_silicon": False}


def finder(*present):
    return lambda name: ("/bin/" + name) if name in present else None


class PlanTests(unittest.TestCase):
    def test_auto_apple_silicon_uses_mlx(self):
        plan = si.plan_install(MAC, "auto", finder("brew"))
        self.assertEqual(plan["engine"], "mlx")
        self.assertTrue(plan["auto"])
        self.assertIn("mlx-lm[train]>=0.25,<1", plan["command"])

    def test_auto_linux_with_brew_uses_ollama(self):
        plan = si.plan_install(LINUX, "auto", finder("brew"))
        self.assertEqual(plan["command"], ["/bin/brew", "install", "ollama"])
        self.assertTrue(plan["auto"])

    def test_linux_without_brew_is_manual(self):
        plan = si.plan_install(LINUX, "auto", finder())
        self.assertFalse(plan["auto"])
        self.assertIn("ollama.com/install.sh", plan["manual"])

    def test_windows_winget(self):
        plan = si.plan_install(WIN, "ollama", finder("winget"))
        self.assertIn("Ollama.Ollama", plan["command"])
        plan = si.plan_install(WIN, "llamacpp", finder("winget"))
        self.assertIn("ggml.llamacpp", plan["command"])

    def test_installed_ollama_only_starts_server(self):
        plan = si.plan_install(LINUX, "ollama", finder("ollama"))
        self.assertTrue(plan["auto"] and plan["installed"])
        self.assertEqual(plan["command_text"], "ollama serve")

    def test_llamacpp_installed_is_not_auto(self):
        self.assertFalse(si.plan_install(MAC, "llamacpp", finder("brew", "llama-server"))["auto"])

    def test_invalid_engines(self):
        with self.assertRaises(ValueError):
            si.plan_install(MAC, "rm -rf", finder())
        with self.assertRaises(ValueError):
            si.plan_install(LINUX, "mlx", finder())


class InstallerApprovalTests(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        app = FastAPI()
        app.include_router(si.router)
        self.client = TestClient(app)

    def test_setup_install_requires_explicit_boolean_approval(self):
        for body in ({"engine": "mlx"}, {"engine": "mlx", "approved": False},
                     {"engine": "mlx", "approved": "true"}, {"engine": "mlx", "approved": 1}):
            with self.subTest(body=body):
                with mock.patch.object(si, "plan_install") as plan:
                    response = self.client.post("/api/setup/install", json=body)
                self.assertIn(response.status_code, (400, 422))
                plan.assert_not_called()

    def test_approved_setup_install_starts_one_job(self):
        plan = {"engine": "mlx", "auto": True, "installed": False, "command": ["/fake/python", "-m", "pip", "install", "mlx-lm[train]>=0.25,<1"]}
        with mock.patch.object(si, "plan_install", return_value=plan), \
                mock.patch.object(si.threading, "Thread") as thread:
            response = self.client.post("/api/setup/install", json={"engine": "mlx", "approved": True})
        self.assertEqual(response.status_code, 200, response.text)
        thread.return_value.start.assert_called_once()


class AvatarTests(unittest.TestCase):
    PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 20

    def test_accepts_png_jpeg_webp(self):
        path = Path(tempfile.mkdtemp()) / "forge-data" / "avatar.bin"
        self.assertEqual(av.save_avatar(self.PNG, path), "image/png")
        self.assertEqual(av.save_avatar(b"\xff\xd8\xff" + b"0" * 9, path), "image/jpeg")
        self.assertEqual(av.save_avatar(b"RIFF\x00\x00\x00\x00WEBPxx", path), "image/webp")
        self.assertTrue(path.exists())

    def test_rejects_bad_files(self):
        path = Path(tempfile.mkdtemp()) / "a.bin"
        for bad in (b"", b"<svg onload=alert(1)>", b"GIF89a" + b"0" * 20, b"\x89PNG\r\n\x1a\n" + b"0" * av.MAX_BYTES):
            with self.assertRaises(ValueError):
                av.save_avatar(bad, path)
        self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
