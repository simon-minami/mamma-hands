import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from mamma_hands.output_sync import BackgroundSync, copy_verified, finished, publish_once


class OutputSyncTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.local = self.root/'local'; self.remote = self.root/'remote'
        self.sync = BackgroundSync(self.local,self.remote,start=False)

    def tearDown(self):
        self.temp.cleanup()

    def checkpoint(self, epoch):
        tmp=self.local/'last.tmp';tmp.write_bytes(f'checkpoint-{epoch}'.encode());tmp.replace(self.local/'last.pt')
        (self.local/'history.json').write_text(json.dumps([epoch]))
        with (self.local/'metrics.jsonl').open('a') as f:f.write(str(epoch)+'\n')

    def test_slow_remote_never_blocks_enqueue_and_pending_coalesces(self):
        self.checkpoint(1);(self.local/'best.pt').write_bytes(b'best-from-epoch-1');self.sync.enqueue(1)
        entered=threading.Event();release=threading.Event();exceptions=[]
        def slow(src,dst):
            entered.set()
            if not release.wait(5):raise RuntimeError('test timeout')
            return copy_verified(src,dst)
        def worker():
            try:publish_once(self.local,copier=slow)
            except Exception as e:exceptions.append(e)
        t=threading.Thread(target=worker);t.start();self.assertTrue(entered.wait(2))
        try:
            started=time.monotonic()
            for epoch in [2,3]:self.checkpoint(epoch);self.sync.enqueue(epoch,final=epoch==3)
            self.assertLess(time.monotonic()-started,1)
            self.assertEqual((self.sync.queue/'inflight'/'last.pt').read_bytes(),b'checkpoint-1')
            self.assertEqual((self.sync.queue/'pending'/'last.pt').read_bytes(),b'checkpoint-3')
            # Appending the live metrics file must not mutate an in-flight snapshot.
            self.assertEqual((self.sync.queue/'inflight'/'metrics.jsonl').read_text(),'1\n')
        finally:release.set();t.join(5)
        self.assertFalse(t.is_alive());self.assertEqual(exceptions,[])
        self.assertEqual((self.remote/'last.pt').read_bytes(),b'checkpoint-1')
        self.assertTrue(publish_once(self.local));self.assertTrue(finished(self.local))
        self.assertEqual((self.remote/'last.pt').read_bytes(),b'checkpoint-3')
        self.assertEqual((self.remote/'best.pt').read_bytes(),b'best-from-epoch-1')
        self.assertEqual(json.loads((self.remote/'sync_complete.json').read_text())['epoch'],3)
        self.assertEqual((self.local/'last.pt').read_bytes(),b'checkpoint-3')

    def test_interrupted_copy_preserves_durable_checkpoint_and_retries(self):
        self.remote.mkdir();(self.remote/'last.pt').write_bytes(b'old')
        self.checkpoint(1);self.sync.enqueue(1,final=True)
        original=__import__('shutil').copyfile
        def fail_copy(src,dst):
            if Path(src).name=='last.pt':
                Path(dst).write_bytes(b'partial');raise OSError('simulated NAS outage')
            return original(src,dst)
        with patch('mamma_hands.output_sync.shutil.copyfile',side_effect=fail_copy):
            with self.assertRaises(OSError):publish_once(self.local)
        self.assertEqual((self.remote/'last.pt').read_bytes(),b'old')
        self.assertTrue((self.sync.queue/'inflight').exists());self.assertFalse(finished(self.local))
        self.assertTrue(publish_once(self.local));self.assertTrue(finished(self.local))
        self.assertEqual((self.remote/'last.pt').read_bytes(),b'checkpoint-1')

    def test_independent_worker_finishes_final_snapshot(self):
        self.checkpoint(1);self.sync.enqueue(1,final=True);self.sync.start()
        try:self.assertEqual(self.sync.process.wait(timeout=15),0)
        finally:
            if self.sync.process.poll() is None:self.sync.process.terminate();self.sync.process.wait()
        self.assertTrue(finished(self.local))
        self.assertEqual(json.loads((self.sync.queue/'worker_status.json').read_text())['state'],'complete')
        # A resumed run must clear the old finish signal and keep current local files.
        resumed=BackgroundSync(self.local,self.remote,start=False)
        self.assertFalse(finished(self.local));self.checkpoint(2);resumed.enqueue(2,final=True)
        publish_once(self.local);self.assertTrue(finished(self.local))

    def test_reject_destination_rebinding(self):
        with self.assertRaises(ValueError):BackgroundSync(self.local,self.root/'different',start=False)

if __name__=='__main__':unittest.main()
