"""Create a lossless recovery archive only after the cache backup is verified."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import zstandard


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps({**value, 'updated_at': time.time()}, indent=2))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--provenance', required=True, type=Path)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--backup-status', required=True, type=Path)
    parser.add_argument('--state-dir', required=True, type=Path)
    args = parser.parse_args()
    args.state_dir.mkdir(parents=True, exist_ok=True)
    status = args.state_dir / 'status.json'
    spec = json.loads(args.provenance.read_text())
    deadline = time.monotonic()+8*3600
    while time.monotonic()<deadline:
        if args.cache.exists() and args.backup_status.exists():
            receipt = json.loads(args.backup_status.read_text())
            if receipt.get('status') == 'complete':
                break
        save(status, {'status': 'waiting_for_verified_backup'})
        time.sleep(15)
    else:
        raise TimeoutError('Verified backup did not become available')
    archive = args.cache.with_suffix('.h5.zst')
    partial = archive.with_suffix('.zst.partial')
    count, raw_digest = 0, hashlib.sha256()
    save(status, {'status': 'compressing', 'source': str(args.cache)})
    try:
        with args.cache.open('rb') as source, partial.open('wb') as output:
            compressor = zstandard.ZstdCompressor(level=3, threads=2, write_checksum=True)
            with compressor.stream_writer(output, closefd=False) as writer:
                while block := source.read(32*1024**2):
                    writer.write(block)
                    raw_digest.update(block)
                    count += len(block)
                    if count % (1024**3) == 0:
                        save(status, {'status': 'compressing', 'bytes_read': count,
                                      'expected_bytes': spec['size_bytes']})
            output.flush()
            os.fsync(output.fileno())
        if count != spec['size_bytes'] or raw_digest.hexdigest() != spec['sha256']:
            raise ValueError('Compression input differs from the verified cache')
        with partial.open('rb') as stream:
            archive_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        partial.replace(archive)
        save(status, {'status': 'complete', 'source_sha256': spec['sha256'],
                      'source_size_bytes': count, 'archive': str(archive),
                      'archive_sha256': archive_sha, 'archive_size_bytes': archive.stat().st_size,
                      'codec': 'zstandard', 'codec_version': zstandard.__version__, 'level': 3})
    except BaseException as error:
        save(status, {'status': 'failed', 'error': type(error).__name__})
        raise


if __name__ == '__main__':
    main()
