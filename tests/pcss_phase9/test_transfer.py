import hashlib
import io
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from scripts.pcss_phase9.archive import chunks,receive,read_index


class Transfer(unittest.TestCase):
    def test_chunking(self):
        idx={str(i):[None,n<<20] for i,n in enumerate([50,49,4,120,5])}
        self.assertEqual([list(g) for g in chunks(idx)],[['0'],['1','2'],['3'],['4']])
        with self.assertRaises(ValueError):
            list(chunks({'a':['x',1],'A':['y',0]}))

    def test_disconnect(self):
        data=b'bytes'
        buf=io.BytesIO()
        with tarfile.open(mode='w',fileobj=buf) as tar:
            f=tarfile.TarInfo('demo')
            f.size=len(data)
            tar.addfile(f,io.BytesIO(data))
        idx={'demo':[hashlib.sha256(data).hexdigest(),len(data)]}
        with TemporaryDirectory() as tmp,patch('scripts.pcss_phase9.archive.remote') as get, \
             patch('scripts.pcss_phase9.coordinator.private',return_value=Path(tmp).resolve()), \
             patch('scripts.pcss_phase9.coordinator.time.sleep'):
            get.side_effect=[RuntimeError('client_loop: send disconnect: Connection reset'),buf.getvalue()]
            dst=Path(tmp).resolve()/'copy'
            self.assertEqual(len(receive('job',dst,idx)),1)
            self.assertEqual(get.call_count,2)
            self.assertEqual(receive('job',dst,idx),[])
            self.assertEqual(get.call_count,2)
            self.assertTrue(read_index(dst,idx))
            (dst/'demo').write_bytes(b'error')
            with self.assertRaises(ValueError):
                receive('job',dst,idx)
