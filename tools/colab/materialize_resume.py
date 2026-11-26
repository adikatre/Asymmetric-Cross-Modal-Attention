"""Restore mutable resume inputs from already verified immutable snapshots."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    monitor = args.campaign_dir / 'monitor'
    manifest = json.loads((monitor / 'telemetry/artifact_manifest.json').read_text())
    receipts = json.loads((monitor / 'artifact_receipts.json').read_text())
    selected = {}
    for item in manifest['artifacts']:
        receipt = receipts.get(item['path']+':'+item['sha256'])
        if not receipt:
            continue
        source = Path(receipt['local_path'])
        if item.get('source_path'):
            relative = Path(item['source_path'])
        else:
            parts = Path(item['path']).parts
            if parts[:2] != ('snapshots', 'results'):
                continue
            relative = Path(*parts[3:])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid snapshot restore path')
        if relative.parts[0] not in ('checkpoints', 'metrics', 'predictions'):
            continue
        selected[str(relative)] = (source, item, receipt)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ledger = []
    for relative, (source, item, receipt) in selected.items():
        target = args.output_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        with target.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if target.stat().st_size != item['size_bytes'] or digest != item['sha256']:
            raise ValueError(f'Restored snapshot mismatch: {relative}')
        ledger.append({'path': relative, 'source_snapshot': item['path'], 'sha256': digest,
                       'size_bytes': item['size_bytes'], 'verified_at': receipt['verified_at']})
    (args.output_dir / 'resume_source_manifest.json').write_text(json.dumps({
        'created_at': time.time(), 'source_campaign': str(args.campaign_dir.resolve()),
        'artifacts': ledger, 'numeric_changes': []}, indent=2))
    print(f'Hash-verified {len(ledger)} resume inputs')


if __name__ == '__main__':
    main()
