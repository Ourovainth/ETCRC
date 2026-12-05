import os
from pathlib import Path
import tempfile
import time
import unittest
from runner.supervision import acquire,detach


class SupervisionTests(unittest.TestCase):
    def test_background_owns_lock_after_launcher_returns(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            ready=folder/'ready'
            with acquire(folder) as handle:
                proc=detach(['-c',f"import os,time;open({str(ready)!r},'w').write(str(os.getsid(0)));time.sleep(0.5)"],folder,handle)
            for _ in range(100):
                if ready.exists() and ready.stat().st_size:break
                time.sleep(.01)
            self.assertNotEqual(int(ready.read_text()),os.getsid(0))
            with self.assertRaises(SystemExit):acquire(folder)
            proc.wait(timeout=3)
            for _ in range(120):
                try:
                    with acquire(folder):break
                except SystemExit:time.sleep(.01)
            else:self.fail('worker still holds lock')
