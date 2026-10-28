import sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import setup_profile as sp


def rt(id, runtime, score, available=True):
    return {"id": id, "runtime": runtime, "score": score, "available": available}


class RecommendTests(unittest.TestCase):
    def test_picks_highest_available(self):
        got = sp.recommend([rt("mlx", "mlx", 100, False), rt("ollama", "ollama", 70), rt("llamacpp", "openai_compatible", 65)])
        self.assertEqual(got["id"], "ollama")

    def test_cloud_endpoint_is_selectable_but_not_auto_recommended(self):
        cloud = {**rt("cloud_endpoint", "openai_compatible", 10, True), "requires_configuration": True}
        self.assertIsNone(sp.recommend([cloud]))

    def test_none_available(self):
        self.assertIsNone(sp.recommend([rt("mlx", "mlx", 100, False)]))


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "forge-data" / "profile.json"

    def test_roundtrip_persists(self):
        saved = sp.save_profile({"runtime": "mlx", "display_name": " Ada ", "email": "ada@example.com"}, {"system": {"os": "Darwin"}}, self.path)
        loaded = sp.load_profile(self.path)
        self.assertEqual(loaded["display_name"], "Ada")
        self.assertTrue(loaded["completed"])
        self.assertEqual(loaded["completed_at"], saved["completed_at"])

    def test_no_secrets_fields(self):
        sp.save_profile({"runtime": "mlx", "api_key": "sk-secret", "hf_token": "hf_x"}, None, self.path)
        self.assertNotIn("secret", self.path.read_text())
        self.assertNotIn("hf_x", self.path.read_text())

    def test_rejects_bad_input(self):
        for bad in ({"runtime": "bogus"}, {"runtime": "openai_compatible"}, {"runtime": "mlx", "email": "nope"},
                    {"runtime": "openai_compatible", "endpoint": "ftp://x"}, {"runtime": "mlx", "ssh_host": "a b"},
                    {"runtime": "mlx", "runtime_choice": "cloud_endpoint"}, {"runtime": "ollama", "runtime_choice": "unknown"}):
            with self.assertRaises(ValueError):
                sp.save_profile(bad, None, self.path)

    def test_legacy_openai_compatible_profile_defaults_choice(self):
        saved = sp.save_profile({"runtime": "openai_compatible", "endpoint": "https://api.example.com/v1"}, None, self.path)
        self.assertEqual(saved["runtime_choice"], "openai_compatible")

    def test_runtime_choice_roundtrip(self):
        saved = sp.save_profile({"runtime": "openai_compatible", "runtime_choice": "cloud_endpoint",
                                 "endpoint": "https://inference.example.com/v1", "model": "demo-model"}, None, self.path)
        self.assertEqual(saved["runtime_choice"], "cloud_endpoint")
        self.assertEqual(sp.load_profile(self.path)["endpoint"], "https://inference.example.com/v1")

    def test_profile_persistence_excludes_api_keys_and_keeps_preferences(self):
        sp.save_profile({"runtime": "mlx", "display_name": "Ada", "api_key": "secret-value",
                         "hf_token": "token-value", "model": "mlx-community/model"}, None, self.path)
        content = self.path.read_text()
        self.assertNotIn("secret-value", content)
        self.assertNotIn("token-value", content)
        self.assertIn("mlx-community/model", content)

    def test_missing_or_corrupt_is_not_completed(self):
        self.assertIsNone(sp.load_profile(self.path))
        self.path.parent.mkdir(parents=True)
        self.path.write_text("{not json")
        self.assertIsNone(sp.load_profile(self.path))

    def test_reset(self):
        sp.save_profile({"runtime": "mlx"}, None, self.path)
        sp.reset_profile(self.path)
        self.assertIsNone(sp.load_profile(self.path))


class DetectTests(unittest.TestCase):
    def test_detect_all_shape(self):
        d = sp.detect_all()
        self.assertEqual({"system", "runtimes", "recommended", "accounts", "detected_at"}, set(d))
        self.assertEqual([r["id"] for r in d["runtimes"]], ["mlx", "transformers", "ollama", "llamacpp", "lmstudio", "cloud_endpoint"])
        self.assertTrue(all(r["runtime"] in sp.RUNTIMES for r in d["runtimes"]))


if __name__ == "__main__":
    unittest.main()
