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

    def test_extended_dns_recovery(self):
        from scripts.pcss_phase9.coordinator import retry
        from unittest.mock import Mock
        with TemporaryDirectory() as tmp,patch('scripts.pcss_phase9.coordinator.private',return_value=Path(tmp).resolve()), \
             patch('scripts.pcss_phase9.coordinator.time.sleep') as wait:
            query=Mock(side_effect=[RuntimeError('ssh: Could not resolve hostname') for _ in range(9)]+['closed'])
            self.assertEqual(retry(query),'closed')
            self.assertEqual([k.args[0] for k in wait.call_args_list],[10,20,40,80,160,300,600,600,600])
            broken=Mock(side_effect=RuntimeError('host key mismatch'))
            with self.assertRaisesRegex(RuntimeError,'host key'):
                retry(broken)
            self.assertEqual(broken.call_count,1)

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
