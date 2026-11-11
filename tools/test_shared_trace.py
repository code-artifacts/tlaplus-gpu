import struct
import tempfile
from pathlib import Path
import unittest
from check_shared_trace import check

class TraceIntegrityTest(unittest.TestCase):
    def fixture(self,root):
        # Duplicate transitions are preserved; exactly one call accepts the identity.
        header=(0x5348504149523031,1,1,10,5000,0,1,0)
        body=b''.join(struct.pack('=10q',0,0,0,37,49,1,int(i==0),1,0,0) for i in range(5000))
        path=root/'segment-000000.bin'
        path.write_bytes(struct.pack('=8q',*header)+struct.pack('=q',0)+body)
        return path
    def test_duplicates_beyond_4096_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            result=check(Path(d),0);self.assertEqual(result['layers'],[])
            self.fixture(Path(d));result=check(Path(d),1)
            self.assertEqual(result['layers'][0]['candidates'],5000)
            self.assertEqual(result['layers'][0]['accepted'],1)
    def test_missing_truncated_reordered_extra_and_duplicate_accept_fail(self):
        for change in ('missing','truncate','ordinal','extra','double_accept','id_changed'):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as d:
                root=Path(d);p=self.fixture(root);data=bytearray(p.read_bytes())
                if change=='missing':p.unlink()
                elif change=='truncate':p.write_bytes(data[:-1])
                elif change=='ordinal':struct.pack_into('=q',data,56,1);p.write_bytes(data)
                elif change=='extra':(root/'segment-000001.bin').write_bytes(data)
                elif change=='double_accept':struct.pack_into('=q',data,72+80+48,1);p.write_bytes(data)
                else:struct.pack_into('=q',data,72+80+24,38);p.write_bytes(data)
                with self.assertRaises(ValueError):check(root,1)

if __name__=='__main__':unittest.main()
