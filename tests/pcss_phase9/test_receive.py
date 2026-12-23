from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import hashlib
import io
import tarfile
from scripts.pcss_phase9.archive import read_index, restore_package


def stream(name,content):
    out=io.BytesIO()
    with tarfile.open(fileobj=out,mode='w') as bundle:
        item=tarfile.TarInfo(name)
        item.size=len(content)
        bundle.addfile(item,io.BytesIO(content))
    return out.getvalue(),{name:[hashlib.sha256(content).hexdigest(),len(content)]}


class Receive(TestCase):
    def test_long_member_resume_preserves_destination(self):
        with TemporaryDirectory() as root:
            dest=Path(root).resolve()/'restored'
            parent='run/runtime/inductor/aotautograd/'+'a'*52+'/'
            for size in (236,251,259):
                n=size-len(str(dest))-1-len(parent)
                name=parent+'b'*n
                path=dest/name
                self.assertGreater(n,0)
                self.assertEqual(len(str(path)),size)
                self.assertGreaterEqual(size+len('.part-'+'0'*19),260)
                data,index=stream(name,b'sealed')
                sig=restore_package(data,dest,index)
                pin=read_index(dest,index)
                self.assertEqual(path.read_bytes(),b'sealed')
                when=path.stat().st_mtime_ns
                self.assertEqual(restore_package(data,dest,index),sig)
                self.assertEqual(path.stat().st_mtime_ns,when)
                self.assertEqual(pin,read_index(dest,index))
                other,_=stream(name,b'failed')
                with self.assertRaises(ValueError):
                    restore_package(other,dest,index)
                self.assertEqual(path.read_bytes(),b'sealed')
                self.assertFalse(list(dest.glob('.p9-part-*')))

    def test_bounds_and_digest(self):
        with TemporaryDirectory() as root:
            dest=Path(root).resolve()/'restored'
            for name in ('../escape','/absolute','x/../y','xx:drive'):
                with self.assertRaises(ValueError):
                    restore_package(stream(name,b'x')[0],dest,stream(name,b'x')[1])
            blob,idx=stream('new/x',b'x')
            idx['new/x'][0]='0'*64
            with self.assertRaises(ValueError):
                restore_package(blob,dest,idx)
            self.assertFalse((dest/'new/x').exists())
