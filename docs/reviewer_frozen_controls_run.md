# Frozen VQA shared-control experiment

This is the first experiment requested on November 17, 2026. It addresses
Reviewer 1 item 1 and Reviewer 2 minor item e. All twelve runs completed on
November 18, 2026 UTC. The owned L4 was stopped automatically after verified
artifact export; a live CLI check confirmed zero active assignments and
0.00 compute units/hour. The remaining balance was 269.88 compute units.
Results and their SHA-256 evidence ledger are preserved under
`outputs/results/frozen_encoder/reviewer_shared_controls/`. Operational
records remain under `runs/colab/` (ignored by Git).

The reviewer notes that **"block applications and aggregation also differ"**
and requests **"a conventional single-block shared baseline and an alternative
parameter-matched control."** The experiment compares four architectures:

| Architecture | Fusion parameters | Block calls | Directional aggregation |
| --- | ---: | ---: | --- |
| Conventional shared | 3,153,408 | 2 | One block shared across directions |
| Sequential shared | 6,306,816 | 4 | Two shared blocks composed in each direction |
| Existing asymmetric | 6,306,816 | 2 | One independent block per direction |
| Existing parallel shared | 6,306,816 | 4 | Average two shared-block outputs per direction |

For the sequential control, each direction computes
`B1(B0(query, original_other), original_other)`. The opposite modality supplies
the original keys/values at both depths. This adds query depth and changes
aggregation; it does not isolate directional specialization by itself.

The canonical frozen notebook supplies the unchanged CLIP ViT-B/32 and
RoBERTa-base encoders, 224px preprocessing, 20-token question limit, top-3,000
answer vocabulary, soft BCE targets, AdamW, AMP, batch size 2,048, twelve-epoch
horizon, paired seeds 7/42/123, and seed/epoch data order. Checkpoint selection
uses the same fixed 10,000-example validation subset, with full validation
after selection. Four architectures times three seeds means twelve runs in
one frozen-control experiment. Fine-tuning and other reviewer experiments
are outside this launch.

## Data recovery and current locations

The original executed notebook used:

```text
/mnt/vqa-data/data/vqa_images_224.h5
/mnt/vqa-data/data/vqa_frozen_features_dcfce3a81574.h5
```

That mount is absent here. Searches found neither cache in connected Drive.
The historical GCS location `gs://prashant-vqa/data/` could not be inspected
with the saved GCP identity, which reports a deleted account. Colab's separate
OAuth identity works.

Official VQA/COCO archives were downloaded to the workspace's `data/zip/`.
Question and answer JSON files were checked against the original experiment's
SHA-256 hashes. The local CPU build created:

```text
/home/adikatre/Asymmetric-Cross-Modal-Attention/data/vqa_images_224.h5
```

It stores 123,287 images in the original sorted train-then-validation order.
JPEGs are read directly from archives to avoid extracting another image tree.
The CPU Pillow resize/crop implementation passed pixel equality against
torchvision across odd/even/extreme image shapes and JPEG round trips.

The local image cache is complete and verified. The controller can stage it
and the metadata in `/content/acma/data/` on one fresh L4. On the current retry,
measured WSL upload throughput was about 4 MB/s, so the VM instead rebuilds
its image cache from the same hash-checked public archives with the verified
Pillow preprocessing path. The complete WSL copy remains preserved. The notebook reconstructs the frozen
feature HDF5 there. Actual cache bytes, encoder state hashes/revisions,
software versions and source fingerprints are bound into run provenance.
Both existing architectures are rerun on the rebuilt cache to support a
comparison within the same environment.

The VM reconstruction was verified against the WSL copy: both completed HDF5
files contain 18,567,190,536 bytes with SHA-256
`19f9d4b3dc7a8d4f745e8296c5b2c3ae658a612816274211833eec8f37734cc9`.
They match byte for byte. The receipt is `image_cache_equivalence.json` in the
current attempt directory.

The first full-data preflight exposed slow HDF5 fancy selections and projected
58.45 hours. A matched 2,048-example read benchmark produced identical full
batch hashes with ordinary row reads, which were 2.5--10 times faster. The
reader now caches the four dataset handles per worker and uses ordinary row
reads. A separate on-VM test verifies exact shuffled batch values and dtypes
against the canonical implementation. Redundant raw target tensors are released
after retaining question/image IDs. Batch size, data order, model, optimizer,
seeds, horizon and selection stay the same. No epoch of the slow-reader attempt
completed; all arms restart under a newly fingerprinted reader configuration.
Records for this stage are under
`runs/colab/acma-r1-shared-frozen-l4-20261117-rowio/` on the same L4.

The completed frozen feature cache is also backed up locally:

```text
/home/adikatre/Asymmetric-Cross-Modal-Attention/data/vqa_frozen_features_dcfce3a81574.h5
/home/adikatre/Asymmetric-Cross-Modal-Attention/data/vqa_frozen_features_dcfce3a81574.h5.zst
```

The HDF5 has 77,632,514,644 bytes and SHA-256
`c21854775d9073be9fc869c5d7c4b20eb5b1cb6e1e954513b1d4a6034be0754c`.
The lossless recovery archive has 18,396,436,063 bytes and SHA-256
`42da22394b94f7bfe3ed181d14e7d04c5f6a892c10e88ad1592e9b26cddcc16a`.
The successful receipts are in the row-reader campaign's `cache-http/` and
`cache-compression/` directories. The earlier SSH mirror failed and is
superseded by the verified HTTP Range backup.

Disk-backed training still spent roughly seventeen minutes per epoch on I/O.
After two completed runs and a durable asymmetric epoch-10 checkpoint, the
same L4 continued using exact cached arrays in system RAM. SHA-256 followed
by full byte equality identified 123,262 unique image feature rows; sharing
these exact rows reduced array storage to 37,225,629,288 bytes. Text states,
masks, targets, shuffled batches and dtypes remain unchanged. Seven on-VM
tests passed, including shuffled multiworker batch equality and checkpoint
metadata checks. All twelve paired initialization checks passed.

The continuation preserves the original scientific configuration hash,
checkpoint compatibility guards, optimizer/scaler/RNG state, selection rule
and seed/epoch sampler. It resumed at the last completed epoch; the unfinished
epoch was repeated. A separate operational manifest and checkpoint metadata
record the RAM backend. Completed summaries were retained without relabeling.
The final campaign is
`runs/colab/acma-r1-shared-frozen-l4-20261117-ram/`.

## Completed frozen results

Each entry uses full validation over 214,354 questions, after checkpoint
selection on the fixed 10,000-question validation subset. All runs completed
twelve epochs. Values are VQA accuracy percent; SD is the sample SD over three
training seeds, not an inferential confidence interval.

| Architecture | Seed 7 | Seed 42 | Seed 123 | Mean ± SD |
| --- | ---: | ---: | ---: | ---: |
| Conventional shared | 59.3900 | 59.5467 | 59.5038 | 59.4802 ± 0.0810 |
| Sequential shared | 60.3122 | 60.3200 | 60.2045 | 60.2789 ± 0.0646 |
| Asymmetric | 59.8593 | 60.1012 | 59.8412 | 59.9339 ± 0.1452 |
| Parallel shared | 59.2274 | 59.3776 | 58.9378 | 59.1809 ± 0.2236 |

The asymmetric arm gains 0.4537 percentage points over the conventional
single-block control and 0.7530 over the parallel parameter-matched control.
The sequential parameter-matched control exceeds asymmetric by 0.3450 points,
with the same ordering in every paired seed. This supports the reviewer's
concern that "block applications and aggregation also differ": these results
do not establish a general benefit of unshared directional parameters.
Sequential depth, aggregation and compute also differ, so this experiment
does not identify a unique causal mechanism or establish modality roles.

The conventional control has 6,004,664 trained head parameters; the other
three have 9,158,072. Each modality projection has 393,728 parameters and the
classifier has 2,063,800; fusion counts appear above. The frozen encoders
contain 212,101,632 parameters. These results answer the frozen part of the
request for "a conventional single-block shared baseline and an alternative
parameter-matched control." Fine-tuned controls remain outside this campaign.

The separate RAM-backend GPU profile uses batch 2,048, FP16 autocast, five
warmup steps and ten synchronized measured steps on the same L4:

| Architecture | Median training step (ms) | Peak allocated (GiB) | Peak reserved (GiB) |
| --- | ---: | ---: | ---: |
| Conventional shared | 190.02 | 4.443 | 5.037 |
| Sequential shared | 370.40 | 7.844 | 8.428 |
| Asymmetric | 191.79 | 4.480 | 5.041 |
| Parallel shared | 379.96 | 7.844 | 8.428 |

These are cached-head measurements, excluding encoder extraction and loader
time. The L4 comfortably fits the largest tested head; 80 GB VRAM was
unnecessary. The profile JSON also contains forward latency and explicitly
incomplete operator-level FLOP coverage. Epoch histories retain actual wall
times, but these span disk and RAM backends and must not be interpreted as a
controlled architecture timing comparison. The field `training_gpu_hours`
is accumulated epoch wall time, including subset validation/checkpoint I/O.

The exported evidence includes twelve summaries, histories and prediction
files, the final report, original configuration, initialization checks,
subset indices, both profiles, encoder/cache provenance and the operational
resume manifest. All 62 exported JSON/NPZ files were freshly byte-hash checked
against the immutable manifest. All 484 checkpoint/result receipts were
checked for local presence, size and recorded SHA identity; this final audit
did not reread every large checkpoint. Predictions were separately checked
against their reported full-validation scores.

## Hardware verification and credit policy

An initial A100 was terminated before training. The L4 verification runtime
was also terminated after testing, while local preprocessing runs. At that
point Colab reported zero active assignments and zero units/hour.

All four heads passed real forward/backward/optimizer, validation and
checkpoint-reload checks on NVIDIA L4 with the intended AMP batch of 2,048.
Both two-block shared controls peaked at 7.78 GiB allocated and 8.43 GiB
reserved. Frozen encoder extraction passed at batch 512, peaking at 1.83 GiB
allocated and 2.17 GiB reserved. These are memory preflights on synthetic
inputs, not accuracy results or steady-state latency measurements.

The tested L4 rate was 1.94 compute units/hour. It has about 22.0 GiB visible
VRAM, 53 GiB system RAM, and 236 GB free disk. Torch 2.14.0, torchvision 0.29.0
and Transformers 5.17.0 are pinned. No purchase is authorized or attempted.

The first unattended launch failed before training: the installed Colab CLI
lost its initial Jupyter connection and leaked a local WebSocket thread. The
controller eventually timed out and terminated that L4. The retry uses SSH
for short setup commands, bounds the runtime probe to two minutes, kills the
local transport process group on timeout, and requires pipeline telemetry
within two minutes of training submission. It permits one retry only after
confirming no remote job has started. Current operational records are under
`runs/colab/acma-r1-shared-frozen-l4-20261117-attempt2/`.

A fresh GPU is allocated only after local preparation completes. The
controller verifies the actual device, checks staging hashes, and launches a
fail-fast remote pipeline. Failures retain local data and diagnostic records;
owned idle/failed runtimes are released. The monitor polls file telemetry
every minute, mirrors immutable checkpoint chunks with hashes, and releases
the owned VM after verified completion. Network failures alone do not prove
the training process has stopped.

The full feature cache was streamed to local `data/` using resumable HTTP
Range downloads with per-range and whole-file SHA-256 verification. This
completed independently of checkpoint export; see the successful receipts
listed above.

The user's five-hour Codex allowance is separate from Colab units. At less
than 5% remaining, preserve useful running computation and terminate an idle
VM. Local preprocessing requires no Colab runtime. The independent controller
and monitor do not require continued model sampling, but depend on WSL and
the Windows host remaining awake and online.

## Files and verification

- `tools/colab/prepare_vqa.py`: resumable public downloads, original metadata
  hashes, CPU HDF5 construction and atomic preparation status.
- `tools/colab/l4_preflight.py`: unchanged-batch GPU memory/optimizer/checkpoint
  and real frozen-encoder inference checks.
- `tools/colab/reviewer_controls.py`: reuses canonical notebook code, adds the
  two shared controls, profiles latency/memory/operator coverage, and publishes
  immutable checkpoints and result artifacts.
- `tools/colab/pipeline.py` and `bootstrap.py`: verified source staging,
  synthetic checkpoint/resume check, data check and frozen experiment.
- `tools/colab/launch.py`: local preparation through owned-runtime launch.
- `tools/colab/monitor.py`: independent file polling, verified artifact export
  and owned-runtime cleanup.
- `tools/colab/mirror_feature_cache.py`: optional independent full-cache copy
  with a size/hash receipt, without delaying checkpoint monitoring.
- `tools/colab/mirror_feature_cache_http.py` and `compress_verified_cache.py`:
  resumable verified feature backup and a lossless recovery archive.
- `tools/colab/memory_features.py` and `cached_resume.py`: exact RAM arrays,
  configuration-bound initialization checks and epoch-boundary continuation.
- `tools/colab/run_cached_resume.py` and `attach_cached_resume.py`: supervised
  continuation on the same owned VM with the existing export/cleanup monitor.
- `tools/colab/materialize_resume.py` and `upload_cache_http.py`: verified
  checkpoint materialization and tested recovery upload, retained for reuse.

The FLOP report explicitly lists operator coverage. `torch.profiler` does not
provide a complete end-to-end FLOP count; its supported-operator total must
not be described as one. Historical 40 GB A100 cost measurements remain
separate from the new L4 measurements.
