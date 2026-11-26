"""Focused transaction tests for the verified Jupyter upload protocol."""
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('uploader', HERE/'upload_cache_http.py')
uploader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(uploader)


class FakeRemote:
    def __init__(self):
        self.remote = PurePosixPath('/content/acma/restore/cache.zst.uploading')
        self.data = None
        self.calls = []
        self.fail = None
        self.statuses = []

    def ensure_parent(self):
        pass

    def metadata(self):
        return None if self.data is None else {'size':len(self.data),'type':'file'}

    def range_bytes(self,start,length,remote_size):
        return self.data[start:start+length]

    def put(self,data,chunk):
        self.calls.append((chunk,len(data)))
        if self.fail == 'before' and chunk != 1:
            raise uploader.UploadError('Ambiguous transport')
        self.data = bytes(data) if chunk == 1 else self.data+data
        if self.fail == 'after' and chunk != 1:
            self.fail = None
            raise uploader.UploadError('Lost response')
        return SimpleNamespace(ok=True)

    def publish_status(self,path,payload):
        self.statuses.append(payload)


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root/'cache.zst'
        self.payload = bytes(range(256))*11
        self.source.write_bytes(self.payload)
        self.remote = FakeRemote()

    def tearDown(self):
        self.temp.cleanup()

    def upload(self,**kwargs):
        with patch.object(uploader,'Remote',return_value=self.remote),patch.object(uploader.time,'sleep'):
            uploader.upload(self.source,str(self.remote.remote),self.root/'state',lambda:None,'owned',
                            chunk_bytes=1024,**kwargs)

    def test_exact_chunk_codes_and_progress_publishes_only_commits(self):
        self.upload(remote_status_path='/content/acma/pipeline_status.json')
        self.assertEqual(self.remote.data,self.payload)
        self.assertEqual([row[0] for row in self.remote.calls],[1,2,-1])
        self.assertEqual([row['bytes_committed'] for row in self.remote.statuses],[1024,2048,2816,2816])
        self.assertEqual(self.remote.statuses[-1]['status'],'prepared')
        status=json.loads((self.root/'state/status.json').read_text())
        self.assertFalse(status['remote_full_sha256_verified'])

    def test_lost_append_response_reconciles_without_duplicate_write(self):
        self.remote.fail='after'
        self.upload()
        self.assertEqual(self.remote.data,self.payload)
        self.assertEqual(len(self.remote.calls),3)

    def test_uncertain_unapplied_append_is_not_blindly_retried(self):
        self.remote.fail='before'
        with self.assertRaises(uploader.UploadError):self.upload()
        self.assertEqual(self.remote.data,self.payload[:1024])
        self.assertEqual(len(self.remote.calls),2)
        manifest=json.loads((self.root/'state/upload.json').read_text())
        self.assertIsNotNone(manifest['pending'])
        self.assertEqual(manifest['offset'],1024)

    def test_successful_resume_does_not_append_again(self):
        self.upload()
        count=len(self.remote.calls)
        self.upload()
        self.assertEqual(len(self.remote.calls),count)
        self.assertEqual(self.remote.data,self.payload)

    def test_changed_source_refuses_resume(self):
        self.upload()
        count=len(self.remote.calls)
        self.source.write_bytes(b'changed-source')
        with self.assertRaises(uploader.UploadError):self.upload()
        self.assertEqual(len(self.remote.calls),count)

    def test_existing_unowned_remote_file_is_not_overwritten(self):
        self.remote.data=b'unrelated'
        with self.assertRaises(uploader.UploadError):self.upload()
        self.assertEqual(self.remote.calls,[])

    def test_metadata_explicitly_requests_no_content(self):
        remote=uploader.Remote(lambda:('https://example.invalid',{'token':'secret'}),str(self.remote.remote))
        calls=[]
        def request(*args,**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(status_code=200,ok=True,json=lambda:{'type':'file','size':12})
        remote.http.request=request
        self.assertEqual(remote.metadata()['size'],12)
        self.assertEqual(calls[0]['params']['content'],'0')


if __name__=='__main__':
    unittest.main()
