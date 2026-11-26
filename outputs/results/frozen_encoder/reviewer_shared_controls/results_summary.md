# Frozen VQA shared-control results

Full validation VQA accuracy after selecting each checkpoint on the fixed validation subset.

| Architecture | Seed 7 | Seed 42 | Seed 123 | Mean | Sample SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| symmetric_single | 59.3900 | 59.5467 | 59.5038 | 59.4802 | 0.0810 |
| symmetric_sequential | 60.3122 | 60.3200 | 60.2045 | 60.2789 | 0.0646 |
| asymmetric | 59.8593 | 60.1012 | 59.8412 | 59.9339 | 0.1452 |
| symmetric_matched | 59.2274 | 59.3776 | 58.9378 | 59.1809 | 0.2236 |

Mean paired asymmetric-minus-control differences, in percentage points:

- Versus symmetric_single: +0.4537; paired differences +0.4692, +0.5545, +0.3374.
- Versus symmetric_sequential: -0.3450; paired differences -0.4529, -0.2188, -0.3633.
- Versus symmetric_matched: +0.7530; paired differences +0.6319, +0.7236, +0.9034.

These are three paired training seeds. The single shared block changes capacity; the sequential shared control changes depth and aggregation. The results do not independently establish directional specialization or modality roles as a mechanism.

Latency/memory/operator coverage are in the separate profile JSON. Historical A100 results must remain separate from the new L4 measurements.
