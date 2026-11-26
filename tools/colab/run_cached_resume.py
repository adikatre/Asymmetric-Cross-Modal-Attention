"""Keep the kernel attached to the cache-only resume, with file telemetry."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

root = Path('/content/acma')
output = root / 'output'
source = root / 'source'
status_path = root / 'pipeline_status.json'
started = time.time()


def status(**fields):
    temporary = status_path.with_suffix('.tmp')
    temporary.write_text(json.dumps({'session': os.environ.get('ACMA_SESSION'),
                                     'started_at': started, 'heartbeat_at': time.time(), **fields}, indent=2))
    temporary.replace(status_path)


try:
    configs = list((output / 'metrics').glob('*_config.json'))
    if len(configs) != 1:
        raise ValueError('Expected one preserved scientific configuration')
    config_path = configs[0]
    tag = config_path.stem.removesuffix('_config')
    features = list((root / 'data').glob('vqa_frozen_features_*.h5'))
    if len(features) != 1:
        raise ValueError('Expected one complete restored feature cache')
    validation = output / 'metrics' / f'{tag}_s7_symmetric_single_val_predictions.npz'
    args = [sys.executable, str(source / 'tools/colab/cached_resume.py'),
            '--core', str(source / 'tools/colab/reviewer_controls.py'),
            '--notebook', str(source / 'notebooks/train_evaluate_visualize_colab_frozen_5_gcp.ipynb'),
            '--config', str(config_path), '--features', str(features[0]),
            '--answer-vocab', str(output / 'checkpoints' / f'{tag}_answer_vocab.json'),
            '--validation-metadata', str(validation), '--output-dir', str(output),
            '--reference-metrics', str(source / 'outputs/results/frozen_encoder/metrics')]
    with (root / 'cached_resume.log').open('a') as log:
        process = subprocess.Popen(args, cwd=source, stdout=log, stderr=subprocess.STDOUT,
                                   env={**os.environ, 'PYTHONUNBUFFERED': '1'})
        while process.poll() is None:
            status(status='running', phase='cached_resume', pid=process.pid,
                   log=str(root / 'cached_resume.log'))
            time.sleep(10)
    if process.returncode:
        raise RuntimeError(f'Cache-only resume exited {process.returncode}')
    terminal = json.loads((output / 'status.json').read_text())
    if terminal.get('status') != 'complete':
        raise RuntimeError('Cache-only resume lacks explicit completion status')
    status(status='complete', phase='complete', completion_marker='ACMA_CACHE_RESUME_COMPLETE')
    print('ACMA_CACHE_RESUME_COMPLETE', flush=True)
except BaseException as error:
    status(status='failed', phase='failed', error=repr(error), traceback=traceback.format_exc())
    raise
