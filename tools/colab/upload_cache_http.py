"""Upload a recovery archive through verified Jupyter chunk PUTs.

Uses the existing signed-in Colab CLI environment. It never allocates/stops a
runtime or executes kernel code. Ambiguous append failures are reconciled by
remote size and exact chunk hash; an unproven append is never blindly retried.
The parent must verify the complete remote archive SHA before restoring it.
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import time
from urllib.parse import quote

import requests


class UploadError(RuntimeError):
    pass


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def source_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked_remote(value):
    remote = PurePosixPath(value)
    if not str(remote).startswith('/content/acma/') or '..' in remote.parts or not remote.name.endswith('.uploading'):
        raise UploadError('Use a dedicated /content/acma/... .uploading path')
    return remote


class Remote:
    def __init__(self, endpoint_provider, remote):
        self.endpoint_provider = endpoint_provider
        self.remote = checked_remote(str(remote))
        self.http = requests.Session()

    def request(self, method, path, query=None, **kwargs):
        base, params = self.endpoint_provider()
        params = {**params, **(query or {})}
        url = base.rstrip('/')+'/api/contents/'+quote(str(path).lstrip('/'), safe='/')
        try:
            return self.http.request(method, url, params=params, timeout=(10, 90), **kwargs)
        except requests.RequestException as error:
            # Never include requests exception strings: they contain token URLs.
            raise UploadError('HTTP transport failed ('+type(error).__name__+')') from None

    def metadata(self):
        for attempt in range(3):
            try:
                response = self.request('GET', self.remote, query={'content':'0'})
                if response.status_code == 404:
                    return None
                if not response.ok:
                    raise UploadError('Metadata HTTP '+str(response.status_code))
                model = response.json()
                if model.get('type') != 'file':
                    raise UploadError('Upload target is not a file')
                return model
            except (UploadError, ValueError):
                if attempt == 2:
                    raise UploadError('Remote metadata unavailable after three attempts') from None
                time.sleep(2**attempt)

    def ensure_parent(self):
        for parent in reversed(self.remote.parents):
            if str(parent) in ('/', '/content', '/content/acma'):
                continue
            response = self.request('GET', parent)
            if response.status_code == 404:
                response = self.request('PUT', parent, json={'type':'directory','path':str(parent),'name':parent.name})
            if not response.ok or response.json().get('type') != 'directory':
                raise UploadError('Unable to prepare dedicated upload directory')

    def range_bytes(self, start, length, remote_size):
        base, params = self.endpoint_provider()
        url = base.rstrip('/')+'/files/'+quote(str(self.remote).lstrip('/'), safe='/')
        try:
            with self.http.get(url, params=params, headers={'Range':f'bytes={start}-{start+length-1}'},
                               stream=True, timeout=(10,90)) as response:
                exact = response.status_code == 206 and response.headers.get('Content-Range') == f'bytes {start}-{start+length-1}/{remote_size}'
                whole = response.status_code == 200 and start == 0 and length == remote_size
                if not (exact or whole):
                    raise UploadError('Remote verification range was not honored')
                blocks, count = [], 0
                for block in response.iter_content(1024**2):
                    count += len(block)
                    if count > length:
                        raise UploadError('Oversized verification response')
                    blocks.append(block)
                if count != length:
                    raise UploadError('Incomplete verification response')
                return b''.join(blocks)
        except requests.RequestException as error:
            raise UploadError('Verification transport failed ('+type(error).__name__+')') from None

    def put(self, data, chunk):
        return self.request('PUT', self.remote, json={
            'name':self.remote.name,'path':str(self.remote),'type':'file','format':'base64',
            'content':base64.b64encode(data).decode('ascii'),'chunk':chunk})

    def publish_status(self, path, payload):
        path = PurePosixPath(path)
        if not str(path).startswith('/content/acma/') or '..' in path.parts or path.suffix != '.json':
            raise UploadError('Unexpected recovery status path')
        response = self.request('PUT', path, json={'name':path.name,'path':str(path),
                                'type':'file','format':'text','content':json.dumps(payload)})
        if not response.ok:
            raise UploadError('Recovery upload status publication failed')


def reconcile(remote, pending):
    """Return true only when size and hash prove the entire append happened."""
    start, length = pending['offset'], pending['length']
    for attempt in range(3):
        model = remote.metadata()
        size = int(model['size']) if model else 0
        if size == start+length:
            actual = hashlib.sha256(remote.range_bytes(start, length, size)).hexdigest()
            if actual != pending['sha256']:
                raise UploadError('Ambiguous chunk exists with a wrong hash')
            return True
        if size != start:
            raise UploadError('Partial or excessive remote append; refusing duplicate retry')
        if attempt < 2:
            time.sleep(2**attempt)
    # With an append-only protocol no client can safely prove that a timed-out
    # request will not finish later. Preserve pending intent for manual repair.
    raise UploadError('Ambiguous append has no proven effect; no append retry submitted')


def upload(source, remote_path, state_dir, endpoint_provider, session_name, chunk_bytes=16*1024**2,
           remote_status_path=None):
    source, state_dir = Path(source).resolve(), Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    status_path, manifest_path = state_dir/'status.json', state_dir/'upload.json'
    started = time.time()
    def status(phase, **fields):
        atomic_json(status_path, {'status':phase,'updated_at':time.time(),'started_at':started,
                                  'pid':os.getpid(),'session':session_name,**fields})
    remote = Remote(endpoint_provider, remote_path)
    try:
        status('hashing_source')
        before = source.stat()
        fingerprint = (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)
        identity = {'source':str(source),'size_bytes':source.stat().st_size,'sha256':source_sha(source),
                    'remote':str(remote.remote),'session':session_name,'chunk_bytes':chunk_bytes}
        if identity['size_bytes'] <= 0:
            raise UploadError('Recovery archive must be nonempty')
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest['identity'] != identity:
                raise UploadError('Resume identity/source SHA changed')
        else:
            remote.ensure_parent()
            if remote.metadata() is not None:
                raise UploadError('Remote file exists without this uploader ownership record')
            manifest = {'format':'jupyter_chunk_upload_v1','identity':identity,'offset':0,
                        'chunks':[],'pending':None,'finalized':False}
            atomic_json(manifest_path, manifest)
        def commit(pending):
            manifest['chunks'].append(pending)
            manifest['offset'] = pending['offset']+pending['length']
            manifest['finalized'] = pending['chunk']==-1
            manifest['pending'] = None
            atomic_json(manifest_path, manifest)
            if remote_status_path:
                now = time.time()
                remote.publish_status(remote_status_path, {'status':'running','phase':'cache_restore_upload',
                    'started_at':started,'heartbeat_at':now,'progress_at':now,
                    'bytes_committed':manifest['offset'],'total_bytes':identity['size_bytes']})
        if manifest['pending']:
            if reconcile(remote, manifest['pending']):
                commit(manifest['pending'])
        model = remote.metadata()
        size = int(model['size']) if model else 0
        if size != manifest['offset']:
            raise UploadError('Remote upload extent differs from committed offset')
        if size:
            status('verifying_resume_edges', committed_bytes=size)
            edge = min(1024**2, size)
            with source.open('rb') as stream:
                for offset in sorted({0,size-edge}):
                    stream.seek(offset)
                    if remote.range_bytes(offset, edge, size) != stream.read(edge):
                        raise UploadError('Remote prefix does not match unchanged source')
        with source.open('rb') as stream:
            while manifest['offset'] < identity['size_bytes']:
                current = source.stat()
                if (current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns) != fingerprint:
                    raise UploadError('Source changed during upload')
                offset = manifest['offset'];stream.seek(offset)
                data = stream.read(min(chunk_bytes, identity['size_bytes']-offset))
                chunk = 1 if offset == 0 else (-1 if offset+len(data)==identity['size_bytes'] else len(manifest['chunks'])+1)
                pending = {'offset':offset,'length':len(data),'sha256':hashlib.sha256(data).hexdigest(),
                           'chunk':chunk,'submitted_at':time.time()}
                manifest['pending'] = pending;atomic_json(manifest_path, manifest)
                status('uploading', committed_bytes=offset,total_bytes=identity['size_bytes'])
                try:
                    response = remote.put(data,chunk)
                    accepted = response.ok
                except UploadError:
                    accepted = False
                if not accepted:
                    reconcile(remote,pending)
                else:
                    model = remote.metadata()
                    if not model or int(model['size']) != offset+len(data):
                        reconcile(remote,pending)
                commit(pending)
        if not manifest['finalized']:
            # Single-chunk uploads began with chunk1; an empty final chunk is
            # byte-idempotent and safely completes Jupyter's post-save phase.
            response = remote.put(b'',-1)
            if not response.ok:
                raise UploadError('Empty finalization chunk was rejected')
            manifest['finalized'] = True;atomic_json(manifest_path,manifest)
        model = remote.metadata()
        if not model or int(model['size']) != identity['size_bytes']:
            raise UploadError('Final uploaded size mismatch')
        current = source.stat()
        if (current.st_dev,current.st_ino,current.st_size,current.st_mtime_ns) != fingerprint:
            raise UploadError('Source changed during upload')
        status('complete', committed_bytes=identity['size_bytes'],remote=str(remote.remote),
               source_sha256=identity['sha256'],remote_full_sha256_verified=False,
               verification='Remote size and committed chunks; parent must verify whole archive SHA')
        if remote_status_path:
            now = time.time()
            remote.publish_status(remote_status_path, {'status':'prepared','phase':'cache_restore_uploaded',
                'started_at':started,'heartbeat_at':now,'progress_at':now,
                'bytes_committed':manifest['offset'],'total_bytes':identity['size_bytes']})
    except Exception as error:
        status('failed', error_type=type(error).__name__,
               error=str(error) if isinstance(error,UploadError) else 'Upload worker failed')
        raise UploadError('Recovery upload failed; see sanitized status') from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--remote',required=True)
    parser.add_argument('--state-dir',type=Path,required=True)
    parser.add_argument('--chunk-mib',type=int,default=16)
    parser.add_argument('--remote-status-path',help='Optional pre-training recovery progress JSON path')
    args = parser.parse_args()
    if not 1 <= args.chunk_mib <= 32:
        parser.error('chunk-mib must be 1..32')
    args.state_dir.mkdir(parents=True,exist_ok=True)
    lock = (args.state_dir/'worker.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from colab_cli.common import state
    def endpoint():
        session = state.get_session(args.session)
        return session.url.rstrip('/'),{'authuser':'0','colab-runtime-proxy-token':session.token}
    upload(args.source,args.remote,args.state_dir,endpoint,args.session,args.chunk_mib*1024**2,
           args.remote_status_path)


if __name__=='__main__':
    main()
