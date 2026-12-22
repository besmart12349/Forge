"""Continuum export compatibility, protocol validation, and regression tests."""
import json
import tempfile
import unittest
from pathlib import Path

from continuum_export import BRIDGE, PROTOCOL, REQUEST_SCHEMA, create_continuum_bundle, verify_continuum_bundle


class ContinuumExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def make_model(self, name="model"):
        model = self.root / name
        model.mkdir()
        (model / "config.json").write_text(json.dumps({
            "model_type": "llama", "architectures": ["LlamaForCausalLM"],
            "vocab_size": 32, "hidden_size": 16,
        }))
        (model / "tokenizer.json").write_text('{"version":"1.0","model":{}}')
        (model / "model.safetensors").write_bytes(b"weights-unchanged")
        return model

    def test_directory_bundle_is_engine_neutral_and_preserves_model_files(self):
        model = self.make_model()
        before = {p.name: p.read_bytes() for p in model.iterdir() if p.is_file()}
        result = create_continuum_bundle(model, output_format="mlx", source_model="org/model")
        self.assertTrue(result["valid"])
        self.assertEqual(result["integration_status"], "compatible")
        self.assertEqual(before, {p.name: p.read_bytes() for p in model.iterdir() if p.is_file()})
        self.assertTrue((model / "continuum" / "bridge.py").is_file())
        self.assertTrue((model / "continuum" / "request.schema.json").is_file())
        self.assertEqual(result["files"], 5)

    def test_protocol_defines_strict_perseverance_payload_contracts(self):
        contracts = PROTOCOL["payload_contracts"]
        self.assertEqual(contracts["continue"]["one_of_required"], ["message", "checkpoint"])
        self.assertEqual(contracts["done"]["required"], ["result"])
        self.assertEqual(contracts["pause"]["required"], ["reason"])
        self.assertEqual(contracts["dream"]["required"], ["result"])
        self.assertTrue(PROTOCOL["limits"]["model_cannot_extend_budgets"])

    def test_request_schema_defines_opt_in_perseverance_modes(self):
        modes = REQUEST_SCHEMA["properties"]["perseverance"]["properties"]["mode"]["enum"]
        self.assertEqual(modes, ["balanced", "unlimited"])
        self.assertNotIn("perseverance", REQUEST_SCHEMA["required"])

    def test_contract_documents_stream_headers_and_untrusted_bridge_warning(self):
        model = self.make_model()
        result = create_continuum_bundle(model, output_format="mlx", source_model="org/model")
        contract = (Path(result["bundle_path"]) / "MODEL_CONTRACT.md").read_text()
        self.assertIn("POST /v1/chat/completions", contract)
        self.assertIn("X-Continuum-Task-ID", contract)
        self.assertIn("GET /api/tasks/{task_id}/events", contract)
        self.assertIn("not a cryptographic signature", contract)
        compile((Path(result["bundle_path"]) / "bridge.py").read_text(), "bridge.py", "exec")

    def test_verifier_accepts_compatible_version_1_0_bundle(self):
        import hashlib
        model = self.make_model()
        result = create_continuum_bundle(model, output_format="mlx", source_model="org/model")
        bundle = Path(result["bundle_path"])
        protocol_path = bundle / "protocol.json"
        protocol = json.loads(protocol_path.read_text())
        protocol["version"] = "1.0"
        protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
        manifest_path = bundle / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["protocol"]["version"] = "1.0"
        manifest["files_sha256"]["protocol.json"] = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        self.assertTrue(verify_continuum_bundle(bundle)["valid"])

    def test_verifier_rejects_schema_without_perseverance_opt_in(self):
        import hashlib
        model = self.make_model()
        result = create_continuum_bundle(model, output_format="mlx", source_model="org/model")
        bundle = Path(result["bundle_path"])
        schema_path = bundle / "request.schema.json"
        schema = json.loads(schema_path.read_text())
        schema["properties"].pop("perseverance")
        schema_path.write_text(json.dumps(schema, indent=2) + "\n")
        manifest_path = bundle / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files_sha256"]["request.schema.json"] = hashlib.sha256(schema_path.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        with self.assertRaisesRegex(ValueError, "perseverance"):
            verify_continuum_bundle(bundle)

    def test_gguf_uses_sidecar_and_never_changes_file(self):
        gguf = self.root / "model.gguf"
        gguf.write_bytes(b"GGUF-fixture")
        before = gguf.read_bytes()
        result = create_continuum_bundle(gguf, output_format="gguf", source_model="org/model")
        self.assertTrue(result["valid"])
        self.assertEqual(gguf.read_bytes(), before)
        self.assertTrue((self.root / "model.gguf.continuum").is_dir())

    def test_refuses_to_overwrite_existing_bundle(self):
        model = self.make_model()
        create_continuum_bundle(model, output_format="mlx", source_model="org/model")
        with self.assertRaises(FileExistsError):
            create_continuum_bundle(model, output_format="mlx", source_model="org/model")

    def test_rejects_unsupported_ternary_only_artifact(self):
        artifact = self.root / "ternary"
        artifact.mkdir()
        with self.assertRaises(ValueError):
            create_continuum_bundle(artifact, output_format="ternary", source_model="org/model")

    def test_rejects_missing_model_config(self):
        model = self.root / "bad"
        model.mkdir()
        with self.assertRaises(ValueError):
            create_continuum_bundle(model, output_format="mlx", source_model="org/model")

    def test_verifier_rejects_tampered_protocol(self):
        model = self.make_model()
        result = create_continuum_bundle(model, output_format="mlx", source_model="org/model")
        protocol = Path(result["bundle_path"]) / "protocol.json"
        protocol.write_text('{"schema_version":1,"name":"not-continuum"}')
        with self.assertRaises(ValueError):
            verify_continuum_bundle(result["bundle_path"])

    def test_verifier_rejects_tampered_bridge_hash(self):
        model = self.make_model()
        result = create_continuum_bundle(model, output_format="mlx", source_model="org/model")
        bridge = Path(result["bundle_path"]) / "bridge.py"
        bridge.write_text(bridge.read_text() + "\n# modified")
        with self.assertRaisesRegex(ValueError, "integrity"):
            verify_continuum_bundle(result["bundle_path"])

    def test_bridge_accepts_valid_controls_and_ignores_plain_chat(self):
        namespace = {}
        exec(compile(BRIDGE, "<continuum-bridge>", "exec"), namespace)
        parse = namespace["parse_control_message"]
        valid = '{"continuum":"1","action":"checkpoint","payload":{"message":"Saved progress.","checkpoint":{"step":2}}}'
        self.assertEqual(parse(valid)["action"], "checkpoint")
        self.assertEqual(parse(valid)["payload"]["checkpoint"], {"step": 2})
        self.assertIsNone(parse('{"continuum":"1","action":"checkpoint","payload":{"execute":true}}'))
        self.assertIsNone(parse("Hello, this is ordinary model output."))
        self.assertIsNone(parse('{"continuum":"1","action":"execute_shell","payload":{}}'))
        self.assertIsNone(parse('{"continuum":"1","action":"done","extra":true}'))
        self.assertIsNone(parse('{"continuum":"1","action":"done"}'))
        self.assertIsNone(parse('{"continuum":"1","action":[],"payload":{}}'))
        self.assertIsNone(parse('{"continuum":"1","action":"done","payload":{"value":NaN}}'))

    def test_bridge_rejects_noncanonical_key_order_and_payload_order(self):
        namespace = {}
        exec(compile(BRIDGE, "<continuum-bridge>", "exec"), namespace)
        parse = namespace["parse_control_message"]
        self.assertIsNone(parse('{"action":"done","continuum":"1","payload":{"result":"Done."}}'))
        self.assertIsNone(parse('{"continuum":"1","action":"done","payload":{"checkpoint":{},"result":"Done."}}'))

    def test_bridge_rejects_duplicate_keys_and_oversized_payload(self):
        namespace = {}
        exec(compile(BRIDGE, "<continuum-bridge>", "exec"), namespace)
        parse = namespace["parse_control_message"]
        self.assertIsNone(parse('{"continuum":"1","action":"done","action":"pause","payload":{}}'))
        huge = '{"continuum":"1","action":"checkpoint","payload":{"data":"' + ("x" * 66000) + '"}}'
        self.assertIsNone(parse(huge))

    def test_stress_repeated_distinct_exports(self):
        for i in range(40):
            model = self.make_model("model-" + str(i))
            result = create_continuum_bundle(model, output_format="mlx", source_model="org/model-" + str(i))
            self.assertTrue(verify_continuum_bundle(result["bundle_path"])["valid"])


if __name__ == "__main__":
    unittest.main()
