"""Smoke tests for Forge that run without Apple silicon, MLX, or network access.

Run from the project root:  python3 -m unittest discover -s tests -v
"""
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ScorerTests(unittest.TestCase):
    """Answer normalisation used by the public benchmark scorer."""

    @classmethod
    def setUpClass(cls):
        cls.bench = load("benchmark_eval")

    def test_choice_letter_on_last_line(self):
        self.assertEqual(self.bench.normalize_choice("Reasoning...\nB"), "B")

    def test_choice_with_answer_prefix(self):
        self.assertEqual(self.bench.normalize_choice("The answer is C."), "C")

    def test_choice_empty_output(self):
        self.assertEqual(self.bench.normalize_choice("no letter here 123"), "")

    def test_number_uses_hash_marker(self):
        self.assertEqual(self.bench.normalize_number("so 3 + 4 = 7\n#### 1,234"), "1234")

    def test_number_falls_back_to_last_number(self):
        self.assertEqual(self.bench.normalize_number("total is 42"), "42")


class ServerTests(unittest.TestCase):
    """Request validation in the FastAPI server (needs the server's dependencies)."""

    @classmethod
    def setUpClass(cls):
        try:
            cls.server = load("server")
        except ImportError as exc:  # pragma: no cover - depends on local install
            raise unittest.SkipTest("server dependencies not installed: " + str(exc))

    def test_chat_rows_validate(self):
        kind, fields = self.server.validate_rows([{"messages": [{"role": "user", "content": "hi"}]}])
        self.assertEqual((kind, fields), ("chat", ["messages"]))

    def test_completion_rows_validate(self):
        kind, _ = self.server.validate_rows([{"prompt": "2+2", "completion": "4"}])
        self.assertEqual(kind, "completion")

    def test_bad_rows_are_rejected(self):
        with self.assertRaises(ValueError):
            self.server.validate_rows([{"messages": []}])
        with self.assertRaises(ValueError):
            self.server.validate_rows([])

    def test_ssh_host_rejects_option_injection(self):
        pattern = self.server.SSH_HOST_RE
        import re
        self.assertIsNotNone(re.fullmatch(pattern, "root@gpu.example.com"))
        self.assertIsNotNone(re.fullmatch(pattern, "my-gpu-alias"))
        self.assertIsNone(re.fullmatch(pattern, "-oProxyCommand"))
        self.assertIsNone(re.fullmatch(pattern, "-J"))


    def test_cpt_validation(self):
        v = self.server.validate_training_mode
        self.assertIsNone(v("sft", "chat", "local", "lora", 0.0001))
        self.assertIsNone(v("cpt", "text", "local", "lora", 0.0001))
        self.assertIsNone(v("cpt", "text", "local", "full", 0.00005))
        self.assertIsNotNone(v("cpt", "chat", "local", "lora", 0.0001))
        self.assertIsNotNone(v("cpt", "text", "ssh_cuda", "lora", 0.0001))
        self.assertIsNotNone(v("cpt", "text", "local", "full", 0.0001))
        self.assertIsNotNone(v("bogus", "text", "local", "lora", 0.0001))

    def test_train_request_cpt_fields(self):
        req = self.server.TrainRequest(model="mlx-community/Qwen2.5-1.5B-4bit",
                                       dataset_id="abc123",
                                       training_mode="cpt", max_seq_length=2048)
        self.assertEqual(req.training_mode, "cpt")
        self.assertEqual(req.max_seq_length, 2048)
        default = self.server.TrainRequest(model="ml", dataset_id="abc123")
        self.assertEqual(default.training_mode, "sft")
        self.assertIsNone(default.max_seq_length)


    def test_cpt_text_stats(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "train.jsonl").write_text('{"text": "hello world, a longer document for pretraining"}\n{"text": "short"}\n')
            count, mean = self.server.cpt_text_stats(d)
            self.assertEqual(count, 2)
            self.assertGreater(mean, 20)
            self.assertIsNone(self.server.cpt_text_stats(Path(td) / "missing"))

    def test_now_includes_date(self):
        self.assertRegex(self.server.now(), r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")


if __name__ == "__main__":
    unittest.main()
