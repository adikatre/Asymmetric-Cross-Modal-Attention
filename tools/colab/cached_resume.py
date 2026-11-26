#!/usr/bin/env python3
"""Resume the same frozen reviewer campaign using its exact HDF5 cache in RAM.

This operational driver does not build raw datasets or load encoders. The
original scientific configuration and checkpoint guards remain unchanged;
storage/source changes are separately recorded in operational_resume_manifest.
Requires a fresh Linux process, the original runtime and a fully restored output
tree (including the original validation subset and completed-run artifacts).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import re
import time
import traceback

HERE = Path(__file__).resolve().parent
SCIENTIFIC_CELLS = (1, 3, 4, 6, 8, 14, 16, 18, 25, 26, 27)
COMMON_MODULES = ("classifier", "image_projection", "text_projection")
TIMING_NOTE = ("Training wall times span storage backends and cannot be attributed to architecture. "
               "The original synchronized GPU-only profile is unchanged.")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while data := stream.read(32 * 1024 * 1024):
            digest.update(data)
    return digest.hexdigest()


def load_core(core_path, notebook_path, config_path):
    """Verify actual original bytes before importing or executing old sources."""
    config = json.loads(config_path.read_text())
    fingerprint = config["source_fingerprints"]
    for path, name in ((core_path, "entrypoint_sha256"), (notebook_path, "notebook_sha256")):
        if sha256(path) != fingerprint[name]:
            raise ValueError(f"Original scientific source fingerprint mismatch: {path}")
    config_sha = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    run_tag = f"clipB32_224_frozen_top{config['num_answers']}_{config['experiment_version']}_{config_sha[:12]}"
    if config_path.name != f"{run_tag}_config.json":
        raise ValueError("Saved configuration content does not match its original run filename")
    spec = importlib.util.spec_from_file_location("original_reviewer_core", core_path)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    notebook = json.loads(notebook_path.read_bytes())
    sources = {i: core.adapted_source(notebook, i) for i in SCIENTIFIC_CELLS}
    # Retain the actual old epoch sampler and fixed-subset code, bypassing only
    # the raw-dataset replacement/allocation section of the cache-loader cell.
    marker = "# Dedicated loader RNG; recreating an epoch gives the same order for either model."
    cache_source = core.adapted_source(notebook, 23)
    if cache_source.count(marker) != 1:
        raise ValueError("Original canonical epoch-loader source drift")
    loaders_source = cache_source[cache_source.index(marker):]
    for index, source in sources.items():
        compile(source, f"{notebook_path}:cell-{index}", "exec")
    compile(loaders_source, "original-cached-epoch-loaders", "exec")
    compile(core.CONTROL_SOURCE, "original-reviewer-controls", "exec")
    return core, config, config_sha, run_tag, sources, loaders_source


def initialization_references(paths):
    references, inputs = {}, []
    for directory in paths:
        for path in sorted(directory.glob("*_initialization.json")):
            match = re.search(r"_s(7|42|123)(?:_|$)", path.stem)
            if not match:
                continue
            seed, record = match.group(1), json.loads(path.read_text())
            common = {name: record[name] for name in COMMON_MODULES}
            if seed in references and references[seed] != common:
                raise ValueError(f"Conflicting common initialization provenance for seed {seed}")
            references[seed] = common
            inputs.append({"path": str(path.resolve()), "sha256": sha256(path)})
    if set(references) != {"7", "42", "123"}:
        raise ValueError("Original frozen common initialization records required for all three seeds")
    return references, inputs


def validation_metadata(path, expected_question_sha=None):
    from memory_features import SampleIds
    import numpy as np
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as record:
            return SampleIds(record["question_id"], record["image_id"])
    if expected_question_sha and sha256(path) != expected_question_sha:
        raise ValueError("Raw validation questions fingerprint differs from the saved configuration")
    questions = json.loads(path.read_text())["questions"]
    return SampleIds([row["question_id"] for row in questions], [row["image_id"] for row in questions])


def verify_protocol(namespace, config):
    keys = {"NUM_ANSWERS": "num_answers", "EMBED_DIM": "embed_dim", "NUM_HEADS": "heads",
            "DROPOUT": "dropout", "FREEZE_ENCODERS": "freeze_encoders", "BATCH_SIZE": "batch_size",
            "LEARNING_RATE": "head_lr", "ENCODER_LR": "encoder_lr", "WEIGHT_DECAY": "weight_decay",
            "MAX_GRAD_NORM": "grad_clip", "GRAD_ACCUM_STEPS": "grad_accum_steps", "EPOCHS": "epochs",
            "WARMUP_EPOCHS": "warmup_epochs", "USE_AMP": "use_amp", "MAX_SAMPLES": "max_samples",
            "VAL_SUBSET_SEED": "val_subset_seed", "EVAL_SUBSET_SIZE": "val_subset_size",
            "IMAGE_HIDDEN_DIM": "image_hidden_dim", "TEXT_HIDDEN_DIM": "text_hidden_dim",
            "MAX_QUESTION_LEN": "question_length", "EXPERIMENT_VERSION": "experiment_version"}
    for variable, key in keys.items():
        if namespace[variable] != config[key]:
            raise ValueError(f"Saved protocol differs from actual old-core value: {variable}")
    if namespace["NUM_WORKERS"] != 8 or namespace["PREFETCH_FACTOR"] != 2:
        raise ValueError("Resume requires the original eight workers and prefetch factor two")
    if namespace["SEEDS"] != (7, 42, 123) or not config["freeze_encoders"]:
        raise ValueError("Only the original three-seed frozen protocol is supported")


def bind_operational_writers(namespace, operational_resume):
    """Annotate new artifacts without changing numeric payloads or old guards."""
    original_checkpoint = namespace["save_checkpoint"]
    original_json = namespace["save_json"]

    def save_checkpoint(payload, path):
        annotated = {**payload, "operational_resume": operational_resume}
        if "config" in payload:
            annotated["config"] = {**payload["config"], "operational_resume": operational_resume}
        return original_checkpoint(annotated, path)

    def save_json(payload, path):
        if isinstance(payload, dict) and Path(path).name.endswith(("_summary.json", "_final_training_report.json")):
            payload = {**payload, "operational_resume": operational_resume}
        return original_json(payload, path)

    namespace["save_checkpoint"] = save_checkpoint
    namespace["save_json"] = save_json


def run_operational_checks(namespace, output_dir, run_tag, operational_resume):
    """Run original GPU checks once, retaining the original scientific reports."""
    original_metrics = namespace["METRICS_DIR"]
    checks_dir = Path(output_dir) / "operational_checks"
    checks_dir.mkdir(parents=True, exist_ok=True)
    namespace["METRICS_DIR"] = checks_dir
    try:
        preflight = namespace["run_preflight"]()
        namespace["preflight_report"] = preflight
        profile = namespace["profile_controls"]()
    finally:
        namespace["METRICS_DIR"] = original_metrics
    for kind, report in (("preflight", preflight), ("profile", profile)):
        namespace["save_json"]({**report, "operational_resume": operational_resume},
                               original_metrics / f"{run_tag}_memory_{kind}.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, default=HERE / "reviewer_controls.py")
    parser.add_argument("--notebook", type=Path, default=HERE.parents[1] / "notebooks/train_evaluate_visualize_colab_frozen_5_gcp.ipynb")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--answer-vocab", type=Path, required=True)
    parser.add_argument("--validation-metadata", type=Path, required=True,
                        help="Existing full-val prediction NPZ, or original validation question JSON")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-metrics", type=Path, action="append", default=[])
    parser.add_argument("--max-unique-images", type=int, default=130_000)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--validate-source", action="store_true")
    args = parser.parse_args(argv)
    core, config, config_sha, run_tag, sources, loaders_source = load_core(args.core, args.notebook, args.config)
    if args.validate_source:
        print(f"Verified original sources and configuration: {config_sha}")
        return 0
    if os.name != "posix" or multiprocessing.get_context().get_start_method() != "fork":
        raise RuntimeError("Read-only shared RAM storage requires Linux fork DataLoader workers")
    if not args.output_dir.is_dir():
        raise ValueError("Restore the original output tree before resuming")
    restored_config = args.output_dir / "metrics" / f"{run_tag}_config.json"
    subset_path = args.output_dir / "metrics" / f"{run_tag}_val_subset_indices.json"
    if not restored_config.exists() or json.loads(restored_config.read_text()) != config or not subset_path.exists():
        raise ValueError("Original restored configuration and validation subset are required")
    references, reference_inputs = initialization_references([*args.reference_metrics, args.output_dir / "metrics"])
    # Bind restored state actually consumed by finish_run/run_training as well as
    # the original immutable config. A transport receipt remains a separate fact.
    restored_inputs = [path for folder in ("metrics", "checkpoints")
                       for path in sorted((args.output_dir / folder).glob(f"{run_tag}*"))
                       if path.is_file() and path != restored_config and path != subset_path]
    telemetry = core.Telemetry(args.output_dir)
    publisher = core.ArtifactPublisher(args.output_dir)
    manifest = {"format": "frozen_cache_operational_resume_v1", "created_at": time.time(),
                "scientific_config_sha256": config_sha, "original_source_fingerprints": config["source_fingerprints"],
                "operational_sources": {str(path.resolve()): sha256(path) for path in
                                        (Path(__file__), HERE / "memory_features.py")},
                "adapted_cell_sha256": {str(i): hashlib.sha256(s.encode()).hexdigest() for i, s in sources.items()},
                "original_epoch_loaders_sha256": hashlib.sha256(loaders_source.encode()).hexdigest(),
                "original_control_extension_sha256": hashlib.sha256(core.CONTROL_SOURCE.encode()).hexdigest(),
                "io_backend": "exact_image_dedup_readonly_ram_v1", "resume_granularity": "epoch_boundary",
                "timing_interpretation": TIMING_NOTE,
                "preserved_completed_runs": "Existing completed summaries retain their original source identities, numeric values, and row-reader timing records.",
                "scientific_changes": [], "durability": "This manifest proves local input checks only; external backup is separately verified.",
                "inputs": [{"path": str(path.resolve()), "sha256": sha256(path)} for path in
                           (args.config, args.answer_vocab, args.validation_metadata, subset_path)] + reference_inputs,
                "restored_training_inputs": [{"path": str(path.resolve()), "size_bytes": path.stat().st_size,
                                               "sha256": sha256(path)} for path in restored_inputs]}

    def publish_manifest():
        path = args.output_dir / "operational_resume_manifest.json"
        core.atomic_json(path, manifest)
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        relative = Path("snapshots/results") / digest[:16] / path.name
        destination = args.output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        publisher.artifacts[str(relative)] = {"path": str(relative), "size_bytes": len(data), "sha256": digest}
        publisher.flush()

    def progress(**values):
        if values.get("phase") == "checkpoint_ready":
            telemetry.update(phase="publishing_checkpoint", epoch=values["epoch"])
            name = Path(values["checkpoint"]).name.removesuffix("_latest.pt")
            publisher.checkpoint(values["checkpoint"], name, values["epoch"], "latest")
            publisher.checkpoint(values["best_checkpoint"], name, values["best_epoch"], "best")
            publisher.compact_results()
        telemetry.update(**values)

    try:
        from memory_features import load_memory_features, sha256_file
        import torch
        os.environ["VQA_OUTPUT_DIR"] = str(args.output_dir.resolve())
        os.environ["VQA_DATA_DIR"] = str(args.features.parent.resolve())
        namespace = {"__name__": "cached_reviewer_resume", "SOURCE_FINGERPRINTS": config["source_fingerprints"],
                     "CONTROL_TYPES": core.CONTROL_TYPES, "REQUESTED_VARIANTS": tuple(config["models"]),
                     "REFERENCE_INITIALIZATIONS": references, "report_progress": progress}
        for index in (1, 3, 4, 6, 8, 14, 16, 18):
            exec(compile(sources[index], f"{args.notebook}:cell-{index}", "exec"), namespace)
        verify_protocol(namespace, config)
        if namespace["device"].type != "cuda":
            raise RuntimeError("The existing campaign requires its recorded CUDA environment")
        actual_runtime = {"gpu": torch.cuda.get_device_name(0), "torch_version": str(torch.__version__),
                          "transformers_version": str(namespace["transformers"].__version__)}
        if actual_runtime != config["runtime"]:
            raise ValueError("Runtime differs from original campaign; checkpoint guards remain unchanged")
        # Fail before hashing the 77 GB input or allocating the RAM feature pool.
        actual_feature_sha = sha256_file(args.features, progress)
        if actual_feature_sha != config["feature_cache_content_sha256"]:
            raise ValueError("Frozen feature file bytes differ from the original campaign")
        manifest["inputs"].append({"path": str(args.features.resolve()), "sha256": actual_feature_sha,
                                   "size_bytes": args.features.stat().st_size})
        samples = validation_metadata(args.validation_metadata, config["data_fingerprint"].get(
                                     "v2_OpenEnded_mscoco_val2014_questions.json"))
        vocab = json.loads(args.answer_vocab.read_text())
        if hashlib.sha256(json.dumps(vocab, sort_keys=True).encode()).hexdigest() != config["vocab_sha256"]:
            raise ValueError("Answer vocabulary differs from the original campaign")
        expected_shapes = {split: {"image_features": (n, 50, 768), "text_features": (n, 20, 768),
                                  "attention_mask": (n, 20), "answer_target": (n, 3000)}
                           for split, n in (("train", 435073), ("val", 214354))}
        datasets, priors, memory_report = load_memory_features(
            args.features, max_unique_images=args.max_unique_images, expected_shapes=expected_shapes,
            validation_samples=samples, progress=progress)
        namespace.update(EXPERIMENT_CONFIG=config, CONFIG_SHA256=config_sha, RUN_TAG=run_tag,
                         FEATURE_CACHE_SHA256=config["feature_cache_sha256"], FEATURES_H5=args.features,
                         answer_to_idx=vocab, idx_to_answer={int(v): k for k, v in vocab.items()},
                         answer_priors=torch.from_numpy(priors), train_ds=datasets["train"], val_ds=datasets["val"])
        loader_kwargs = {"num_workers": namespace["NUM_WORKERS"], "pin_memory": True,
                         "prefetch_factor": namespace["PREFETCH_FACTOR"]}
        namespace["_loader_kwargs"] = loader_kwargs
        namespace["train_loader"] = namespace["DataLoader"](datasets["train"], batch_size=namespace["BATCH_SIZE"], shuffle=True, **loader_kwargs)
        namespace["val_loader"] = namespace["DataLoader"](datasets["val"], batch_size=namespace["BATCH_SIZE"], shuffle=False, **loader_kwargs)
        exec(compile(loaders_source, "original-cached-epoch-loaders", "exec"), namespace)
        for index in (25, 26, 27):
            exec(compile(sources[index], f"{args.notebook}:cell-{index}", "exec"), namespace)
        exec(compile(core.CONTROL_SOURCE, "original-reviewer-controls", "exec"), namespace)
        namespace["ACTIVE_MODEL_TYPES"] = tuple(config["models"])
        if namespace["runtime_metadata"]() != config["runtime"]:
            raise ValueError("Runtime differs from original campaign; checkpoint guards remain unchanged")
        operational_resume = {
            "io_backend": manifest["io_backend"], "parent_config_sha256": config_sha,
            "driver_sha256": manifest["operational_sources"][str(Path(__file__).resolve())],
            "memory_module_sha256": manifest["operational_sources"][str((HERE / "memory_features.py").resolve())],
            "timing_interpretation": TIMING_NOTE}
        manifest["operational_resume"] = operational_resume
        bind_operational_writers(namespace, operational_resume)
        # Check saved common initialization before any optimizer/training work.
        for seed in namespace["SEEDS"]:
            for variant in namespace["ACTIVE_MODEL_TYPES"]:
                model = namespace["make_paired_model"](variant, seed)
                del model
        namespace["gc"].collect()
        torch.cuda.empty_cache()
        manifest.update(memory_cache=memory_report, runtime=namespace["runtime_metadata"](),
                        answer_priors_sha256=hashlib.sha256(memoryview(priors).cast("B")).hexdigest(),
                        validation_subset_verified=True, initialization_verified=True)
        publish_manifest()
        if args.prepare_only:
            telemetry.update(status="prepared", phase="cache_only_resume_ready", **memory_report)
            return 0
        telemetry.update(phase="memory_backend_preflight", **memory_report)
        run_operational_checks(namespace, args.output_dir, run_tag, operational_resume)
        publisher.compact_results()
        if args.preflight_only:
            telemetry.update(status="preflight_complete", phase="preflight_complete")
            return 0
        telemetry.update(phase="resuming_original_campaign", **memory_report)
        namespace["run_controls"]()
        publisher.compact_results()
        publisher.complete = True
        publisher.flush()
        telemetry.update(status="complete", phase="complete")
        return 0
    except BaseException as error:
        telemetry.update(status="failed", phase="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        telemetry.close()


if __name__ == "__main__":
    raise SystemExit(main())
