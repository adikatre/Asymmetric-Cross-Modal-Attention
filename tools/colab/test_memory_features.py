"""Exact-value and provenance tests for the storage-only frozen resume path."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    import h5py
    import numpy as np
    import memory_features as memory
except ImportError:
    h5py = np = memory = None
import cached_resume


@unittest.skipIf(memory is None, "Requires NumPy and h5py")
class MemoryStorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "features.h5"
        rng = np.random.default_rng(7)
        self.arrays = {}
        # Include duplicate images across and within splits, and equal floats
        # with unequal bytes (+0/-0) and distinct NaN payloads.
        images = rng.normal(size=(5, 3, 4)).astype(np.float16)
        images[0].flat[0] = 0
        images[1] = images[0]
        images[1].view(np.uint16).flat[0] = 0x8000
        images[2] = images[0]
        images[2].view(np.uint16).flat[0] = 0x7E01
        images[3] = images[2]
        images[3].view(np.uint16).flat[0] = 0x7E02
        with h5py.File(self.path, "w") as cache:
            for split, order in (("train", [4, 0, 1, 0, 2, 4, 3]), ("val", [3, 4, 0, 2])):
                n = len(order)
                fields = (images[order], rng.normal(size=(n, 2, 4)).astype(np.float16),
                          rng.integers(0, 2, size=(n, 2), dtype=np.int8),
                          (rng.integers(0, 4, size=(n, 5)) / 3).astype(np.float32))
                self.arrays[split] = fields
                group = cache.create_group(split)
                for name, array in zip(memory.FIELDS, fields):
                    group[name] = array
        self.samples = memory.SampleIds(np.arange(4) + 10, np.arange(4) + 20)

    def load(self, **kwargs):
        return memory.load_memory_features(self.path, max_unique_images=5, chunk_rows=2,
                                          validation_samples=self.samples, **kwargs)

    def test_collision_proof_exact_rows_and_priors_with_shuffled_order(self):
        datasets, priors, report = self.load(digest_row=lambda row: b"forced collision")
        self.assertEqual(report["unique_image_rows"], 5)
        self.assertEqual(report["image_equality"], "sha256_then_full_byte_equality")
        for split, order in (("train", [5, 0, 2, 6, 1, 4, 3]), ("val", [3, 1, 0, 2])):
            dataset = datasets[split]
            for index in order:
                for actual, expected in zip(dataset.numpy_row(index), self.arrays[split]):
                    want = expected[index].astype(np.int64) if expected.dtype == np.int8 else expected[index]
                    self.assertEqual(actual.dtype, want.dtype)
                    self.assertEqual(actual.tobytes(), want.tobytes())
            for array in (dataset.image_pool, dataset.image_indices, dataset.text, dataset.masks, dataset.targets):
                self.assertFalse(array.flags.writeable)
                with self.assertRaises(ValueError):
                    array.flat[0] = 0
        self.assertEqual(datasets["val"].samples[2], {"question_id": 12, "image_id": 22})
        canonical = np.zeros(5, dtype=np.float64)
        for target in self.arrays["train"][-1]:
            canonical += target
        canonical = (canonical / 7).astype(np.float32).clip(1e-6, 1 - 1e-6)
        np.testing.assert_array_equal(priors, canonical)

    def test_capacity_and_schema_fail_explicitly(self):
        with self.assertRaisesRegex(MemoryError, "capacity"):
            memory.load_memory_features(self.path, max_unique_images=4, validation_samples=self.samples)
        with self.assertRaisesRegex(MemoryError, "exceeds limit"):
            self.load(max_array_bytes=10)
        with self.assertRaisesRegex(ValueError, "metadata"):
            memory.load_memory_features(self.path, max_unique_images=5)
        with h5py.File(self.path, "a") as cache:
            del cache["train/attention_mask"]
            cache["train/attention_mask"] = np.ones((7, 2), dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "dtype"):
            self.load()

    @unittest.skipIf(memory is None or memory.torch is None, "Requires training Torch environment")
    def test_original_row_reader_and_memory_fork_loader_batches_match(self):
        import torch
        core_path = HERE / "reviewer_controls.py"
        spec = importlib.util.spec_from_file_location("row_core", core_path)
        core = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(core)
        notebook = json.loads((HERE.parents[1] / core.NOTEBOOK).read_text())
        cls = next(node for node in ast.walk(ast.parse(core.adapted_source(notebook, 23)))
                   if isinstance(node, ast.ClassDef) and node.name == "PrecomputedVQADataset")
        namespace = {"torch": torch, "h5py": h5py, "np": np, "Dataset": torch.utils.data.Dataset}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "original-row-reader", "exec"), namespace)
        original = namespace["PrecomputedVQADataset"](self.path, "train")
        datasets, _, _ = self.load()
        for workers in (0, 2):
            loaders = [torch.utils.data.DataLoader(dataset, batch_size=3, shuffle=True, num_workers=workers,
                        generator=torch.Generator().manual_seed(42)) for dataset in (original, datasets["train"])]
            for old, new in zip(*loaders):
                for expected, actual in zip(old, new):
                    self.assertEqual(expected.dtype, actual.dtype)
                    self.assertEqual(expected.numpy().tobytes(), actual.numpy().tobytes())
        # Mutating a returned tensor cannot alter the shared immutable pool.
        row = datasets["train"][0]
        before = datasets["train"].image_pool.tobytes()
        row[0].zero_()
        self.assertEqual(datasets["train"].image_pool.tobytes(), before)


class SourceBindingTests(unittest.TestCase):
    def test_operational_gpu_checks_preserve_reports_and_restore_metrics_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            metrics = output / "metrics"
            metrics.mkdir()
            original = metrics / "run_profile.json"
            original.write_text('{"original": true}')
            namespace = {"METRICS_DIR": metrics}
            calls = []
            def check(kind):
                self.assertEqual(namespace["METRICS_DIR"], output / "operational_checks")
                calls.append(kind)
                return {"kind": kind, "elapsed_s": 3.5}
            namespace.update(run_preflight=lambda: check("preflight"),
                             profile_controls=lambda: check("profile"),
                             save_json=lambda payload, path: path.write_text(json.dumps(payload)))
            metadata = {"io_backend": "exact_image_dedup_readonly_ram_v1"}
            cached_resume.run_operational_checks(namespace, output, "run", metadata)
            self.assertEqual(calls, ["preflight", "profile"])
            self.assertEqual(namespace["METRICS_DIR"], metrics)
            self.assertEqual(namespace["preflight_report"]["kind"], "preflight")
            self.assertEqual(original.read_text(), '{"original": true}')
            for kind in ("preflight", "profile"):
                record = json.loads((metrics / f"run_memory_{kind}.json").read_text())
                self.assertEqual(record["operational_resume"], metadata)
            def fail():
                raise RuntimeError("GPU check failed")
            namespace["run_preflight"] = fail
            with self.assertRaisesRegex(RuntimeError, "GPU check failed"):
                cached_resume.run_operational_checks(namespace, output, "run", metadata)
            self.assertEqual(namespace["METRICS_DIR"], metrics)

    def test_new_artifacts_record_backend_without_mutating_numeric_payload(self):
        checkpoints, json_records = [], []
        namespace = {"save_checkpoint": lambda payload, path: checkpoints.append((payload, path)),
                     "save_json": lambda payload, path: json_records.append((payload, path))}
        metadata = {"io_backend": "exact_image_dedup_readonly_ram_v1", "parent_config_sha256": "original",
                    "driver_sha256": "driver", "memory_module_sha256": "memory",
                    "timing_interpretation": cached_resume.TIMING_NOTE}
        cached_resume.bind_operational_writers(namespace, metadata)
        tensor_sentinel, optimizer_sentinel = object(), object()
        original_config = {"config_sha256": "original", "seed": 7, "model_type": "asymmetric",
                           "runtime": {"gpu": "original"}, "cache_reader": "row_cached_handles_v1"}
        checkpoint = {"config": original_config, "model_state_dict": tensor_sentinel,
                      "optimizer_state_dict": optimizer_sentinel, "epoch": 8, "history": [{"loss": 0.25}]}
        namespace["save_checkpoint"](checkpoint, "run_latest.pt")
        actual = checkpoints[0][0]
        self.assertNotIn("operational_resume", checkpoint)
        self.assertNotIn("operational_resume", original_config)
        self.assertIs(actual["model_state_dict"], tensor_sentinel)
        self.assertIs(actual["optimizer_state_dict"], optimizer_sentinel)
        self.assertIs(actual["history"], checkpoint["history"])
        self.assertEqual({key: actual["config"][key] for key in original_config}, original_config)
        self.assertEqual(actual["config"]["operational_resume"], metadata)
        namespace["save_checkpoint"]({"model": tensor_sentinel}, "preflight_write.pt")
        self.assertEqual(checkpoints[-1][0]["operational_resume"], metadata)
        summary = {"full_val_metrics": {"val_vqa_acc": 60.312194}, "epochs_completed": 12}
        namespace["save_json"](summary, "run_summary.json")
        self.assertEqual(json_records[-1][0]["operational_resume"], metadata)
        self.assertNotIn("operational_resume", summary)
        self.assertIs(json_records[-1][0]["full_val_metrics"], summary["full_val_metrics"])
        history = [{"epoch": 8, "loss": 0.25}]
        namespace["save_json"](history, "run_history.json")
        self.assertIs(json_records[-1][0], history)

    def test_original_config_and_sources_are_preserved(self):
        config_paths = list((HERE.parents[1] / "runs/colab/acma-r1-shared-frozen-l4-20261117-rowio/monitor/artifacts/snapshots/results").glob("*/metrics/*_config.json"))
        if not config_paths:
            self.skipTest("Original campaign snapshot not present")
        config_path = config_paths[0]
        core, config, digest, run, sources, loaders = cached_resume.load_core(
            HERE / "reviewer_controls.py", HERE.parents[1] / "notebooks/train_evaluate_visualize_colab_frozen_5_gcp.ipynb", config_path)
        self.assertTrue(digest.startswith("b34853831dad"))
        self.assertEqual(config["cache_reader"], "row_cached_handles_v1")
        self.assertIn("def load_run_checkpoint(path, model_type, seed):", sources[26])
        self.assertIn("config.get(\"runtime\") != runtime_metadata()", sources[26])
        self.assertIn("1_000_003 * int(epoch)", loaders)
        self.assertNotIn("raw_train_ds", loaders)
        self.assertNotIn("extract_and_save_features", "".join(sources.values()))
        with tempfile.TemporaryDirectory() as temporary:
            changed = Path(temporary) / "core.py"
            changed.write_bytes((HERE / "reviewer_controls.py").read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                cached_resume.load_core(changed, HERE.parents[1] / core.NOTEBOOK, config_path)

    def test_all_three_common_initialization_references_are_available(self):
        reference = HERE.parents[1] / "outputs/results/frozen_encoder/metrics"
        records, inputs = cached_resume.initialization_references([reference])
        self.assertEqual(set(records), {"7", "42", "123"})
        self.assertEqual(len(inputs), 3)
        self.assertEqual(set(records["7"]), set(cached_resume.COMMON_MODULES))


if __name__ == "__main__":
    unittest.main()
