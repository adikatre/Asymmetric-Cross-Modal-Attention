"""Resume a Colab cache backup with bounded, parallel HTTP range reads.

Run with the existing Colab CLI Python environment. No GPU execution, runtime
allocation, or runtime stopping occurs. Credentials never enter saved state.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import quote

import requests


class TransferError(RuntimeError):
    pass


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def region_hash(fd, start, length):
    digest = hashlib.sha256()
    offset = 0
    while offset < length:
        block = os.pread(fd, min(8 * 1024**2, length-offset), start+offset)
        if not block:
            raise TransferError('Incomplete local range')
        digest.update(block)
        offset += len(block)
    return digest.hexdigest()


_thread_local = threading.local()


def fetch_range(endpoint, start, length, total, retries=3):
    """Require an exact 206 response; never accept an ignored Range header."""
    url, params = endpoint
    session = getattr(_thread_local, 'session', None)
    if session is None:
        session = _thread_local.session = requests.Session()
    expected = f'bytes {start}-{start+length-1}/{total}'
    reason = 'unknown'
    for attempt in range(retries):
        try:
            with session.get(url, params=params, headers={'Range': f'bytes={start}-{start+length-1}'},
                             stream=True, timeout=(10, 90)) as response:
                if response.status_code != 206:
                    reason = f'HTTP {response.status_code}'
                    if response.status_code not in (429, 500, 502, 503, 504):
                        raise TransferError(f'Range rejected: {reason}')
                    raise requests.ConnectionError()
                if response.headers.get('Content-Range') != expected:
                    raise TransferError('Unexpected Content-Range')
                blocks, received = [], 0
                for block in response.iter_content(1024**2):
                    received += len(block)
                    if received > length:
                        raise TransferError('Oversized HTTP range')
                    blocks.append(block)
                if received != length:
                    raise TransferError('Incomplete HTTP range')
                return b''.join(blocks)
        except TransferError:
            raise
        except requests.RequestException as error:
            # Request exception strings can contain the token-bearing URL.
            reason = type(error).__name__
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    raise TransferError(f'Range transfer failed after {retries} attempts ({reason})')


def write_all(fd, data, offset):
    view = memoryview(data)
    written = 0
    while written < len(view):
        count = os.pwrite(fd, view[written:], offset+written)
        if count <= 0:
            raise TransferError('Short local range write')
        written += count


def valid_spec(spec):
    remote = Path(spec['path'])
    if remote.parent != Path('/content/acma/data') or remote.suffix != '.h5':
        raise ValueError('Unexpected remote cache path')
    if int(spec['size_bytes']) <= 0 or not re.fullmatch(r'[0-9a-f]{64}', spec['sha256']):
        raise ValueError('Invalid cache provenance')
    return {'path': str(remote), 'size_bytes': int(spec['size_bytes']), 'sha256': spec['sha256']}


def mirror(spec, partial, destination, state_dir, endpoint_provider, workers=4, chunk_bytes=16*1024**2):
    spec = valid_spec(spec)
    partial, destination, state_dir = Path(partial), Path(destination), Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    partial.parent.mkdir(parents=True, exist_ok=True)
    manifest_path, status_path = state_dir/'ranges.json', state_dir/'status.json'
    total = spec['size_bytes']
    started = time.time()

    def status(phase, **fields):
        atomic_json(status_path, {'status': phase, 'updated_at': time.time(), 'started_at': started,
                                  'pid': os.getpid(), 'expected_bytes': total, **fields})

    def verify_full(path):
        with path.open('rb') as stream:
            if path.stat().st_size != total or hashlib.file_digest(stream, 'sha256').hexdigest() != spec['sha256']:
                raise TransferError('Whole cache size/SHA-256 mismatch; not promoted')

    try:
        if destination.exists():
            status('verifying_full_hash', path=str(destination))
            verify_full(destination)
            status('complete', path=str(destination), sha256=spec['sha256'], verified_at=time.time())
            return
        fd = os.open(partial, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            resumed_manifest = manifest_path.exists()
            if resumed_manifest:
                manifest = json.loads(manifest_path.read_text())
                if manifest['source'] != spec or manifest['chunk_bytes'] != chunk_bytes:
                    raise TransferError('Resume manifest belongs to another source or chunk configuration')
            else:
                prefix = os.fstat(fd).st_size
                if prefix > total:
                    raise TransferError('Existing partial is larger than source')
                manifest = {'format': 'http_range_cache_v1', 'source': spec, 'chunk_bytes': chunk_bytes,
                            'prefix': {'size_bytes': prefix}, 'chunks': {}}
                if prefix:
                    status('checking_existing_prefix_edges', prefix_bytes=prefix)
                    endpoint = endpoint_provider()
                    edge_size = min(1024**2, prefix)
                    for offset in sorted({0, prefix-edge_size}):
                        if fetch_range(endpoint, offset, edge_size, total) != os.pread(fd, edge_size, offset):
                            raise TransferError('Existing partial prefix does not match remote edges')
                    status('hashing_existing_prefix', prefix_bytes=prefix)
                    manifest['prefix']['sha256'] = region_hash(fd, 0, prefix)
                else:
                    manifest['prefix']['sha256'] = hashlib.sha256(b'').hexdigest()
                os.fsync(fd)
                atomic_json(manifest_path, manifest)
            prefix = manifest['prefix']['size_bytes']
            status('verifying_resume_ranges', prefix_bytes=prefix)
            if resumed_manifest and region_hash(fd, 0, prefix) != manifest['prefix']['sha256']:
                raise TransferError('Saved prefix changed since its resume receipt')
            expected_ranges = {str(start): min(chunk_bytes, total-start)
                               for start in range(prefix, total, chunk_bytes)}
            for key, record in list(manifest['chunks'].items()):
                if key not in expected_ranges or record['length'] != expected_ranges[key]:
                    raise TransferError('Invalid resume range bounds')
                try:
                    if region_hash(fd, int(key), record['length']) != record['sha256']:
                        del manifest['chunks'][key]
                except TransferError:
                    del manifest['chunks'][key]
            atomic_json(manifest_path, manifest)
            pending = [(int(key), length) for key, length in expected_ranges.items()
                       if key not in manifest['chunks']]
            completed = prefix + sum(row['length'] for row in manifest['chunks'].values())
            with ThreadPoolExecutor(max_workers=workers) as executor:
                for base in range(0, len(pending), workers):
                    endpoint = endpoint_provider()  # Refresh proxy token only in the main thread.
                    batch = pending[base:base+workers]
                    futures = {executor.submit(fetch_range, endpoint, start, length, total): (start, length)
                               for start, length in batch}
                    failures = []
                    for future in as_completed(futures):
                        start, length = futures[future]
                        try:
                            data = future.result()
                            write_all(fd, data, start)
                            os.fsync(fd)
                            manifest['chunks'][str(start)] = {'start': start, 'length': length,
                                                             'sha256': hashlib.sha256(data).hexdigest()}
                            atomic_json(manifest_path, manifest)
                            completed += length
                            status('downloading', completed_bytes=completed, prefix_bytes=prefix,
                                   completed_ranges=len(manifest['chunks']), remaining_ranges=len(expected_ranges)-len(manifest['chunks']))
                        except Exception as error:
                            failures.append(type(error).__name__)
                    if failures:
                        raise TransferError('One or more bounded range transfers failed: '+','.join(failures))
            os.ftruncate(fd, total)
            os.fsync(fd)
        finally:
            os.close(fd)
        status('verifying_full_hash', completed_bytes=total)
        verify_full(partial)
        partial.replace(destination)
        directory = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        status('complete', completed_bytes=total, path=str(destination), sha256=spec['sha256'],
               size_bytes=total, verified_at=time.time())
    except Exception as error:
        # Deliberately do not serialize third-party exception text or URLs.
        status('failed', error_type=type(error).__name__, error=str(error) if isinstance(error, TransferError) else 'Backup worker failed')
        raise TransferError('Cache HTTP backup failed; see sanitized local status') from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--provenance', required=True, type=Path)
    parser.add_argument('--local-data-dir', required=True, type=Path)
    parser.add_argument('--state-dir', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--chunk-mib', type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4 or not 1 <= args.chunk_mib <= 64:
        parser.error('workers must be 1..4 and chunk-mib 1..64')
    spec = valid_spec(json.loads(args.provenance.read_text()))
    args.state_dir.mkdir(parents=True, exist_ok=True)
    lock = (args.state_dir/'worker.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from colab_cli.common import state
    def endpoint():
        session = state.get_session(args.session)
        return (session.url.rstrip('/')+'/files/'+quote(spec['path'].lstrip('/'), safe='/'),
                {'authuser': '0', 'colab-runtime-proxy-token': session.token})
    target = args.local_data_dir/Path(spec['path']).name
    mirror(spec, target.with_suffix('.h5.mirror-part'), target, args.state_dir, endpoint,
           workers=args.workers, chunk_bytes=args.chunk_mib*1024**2)


if __name__ == '__main__':
    main()
