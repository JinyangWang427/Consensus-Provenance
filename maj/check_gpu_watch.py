"""Exercise the idle guard with synthetic telemetry. Never launches an accelerator job."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import gpu_watch as w

QUIET = dict(gpu='test',utilization_pct=0,used_mib=140,free_mib=98000,compute_processes=0)


class GuardTest(unittest.TestCase):
    def test_stability(self):
        window=None
        for tick in range(0,121,30):
            window=w.advance(window,QUIET,tick)
            self.assertEqual(tick-window[1]>=w.HOLD,tick==120)
        for change in (dict(utilization_pct=6),dict(used_mib=2049),dict(free_mib=6000),
                       dict(compute_processes=1)):
            self.assertIsNone(w.advance(window,{**QUIET,**change},150))
        self.assertEqual(w.advance(window,QUIET,190)[1],190)
        self.assertEqual(w.advance(window,dict(QUIET,gpu='other'),150)[1],150)

    def test_separate_baseline(self):
        with tempfile.TemporaryDirectory() as name:
            base=Path(name)
            (base/'pilot.json').write_text('{}')
            new=base/'baseline'
            new.mkdir()
            (new/'armed').touch()
            with patch.object(w,'BASE',base),patch.object(w,'SHARED',base/'lock'), \
                 patch.object(w,'sample',return_value=QUIET),patch.object(w.subprocess,'Popen') as launch:
                worker=launch.return_value
                worker.poll.return_value=0
                worker.returncode=0
                w.guard('test',baseline=True)
                self.assertEqual(launch.call_args.args[0][-1],'maj.baseline_live')
                self.assertTrue((new/'failure.json').exists())
                self.assertEqual((base/'pilot.json').read_text(),'{}')
                self.assertFalse((new/'armed').exists())

    def test_batch_isolation(self):
        with tempfile.TemporaryDirectory() as name:
            base=Path(name)
            (base/'status.json').write_text('existing')
            folder=base/'batch'
            folder.mkdir()
            (folder/'armed').touch()
            with patch.object(w,'BASE',base),patch.object(w,'SHARED',base/'lock'), \
                 patch.object(w,'sample',return_value=QUIET),patch.object(w.subprocess,'Popen') as launch:
                worker=launch.return_value
                worker.poll.return_value=75
                worker.returncode=75
                w.guard('test',batch=True)
                self.assertEqual(launch.call_args.args[0][-1],'maj.batch_live')
                self.assertTrue((folder/'armed').exists())
                self.assertTrue((folder/'status.json').exists())
                self.assertEqual((base/'status.json').read_text(),'existing')

    def test_lock_and_launch(self):
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)
            arm=folder/'armed'
            arm.touch()
            lock=folder/'shared.lock'
            with patch.object(w,'BASE',folder),patch.object(w,'SHARED',lock), \
                 patch.object(w,'sample') as read,patch.object(w.subprocess,'Popen') as launch:
                read.return_value=dict(QUIET,compute_processes=1)
                w.guard('test')
                launch.assert_not_called()
                read.return_value=QUIET
                with w.lock(lock):
                    with self.assertRaises(BlockingIOError):
                        w.guard('test')
                launch.assert_not_called()
                worker=launch.return_value
                worker.poll.side_effect=[None,None]
                worker.pid=101
                worker.returncode=-15
                read.side_effect=[QUIET,dict(QUIET,compute_processes=2)]
                w.guard('test')
                worker.terminate.assert_called_once()
                self.assertTrue(arm.exists())
                read.side_effect=None
                worker.poll.side_effect=None
                worker.poll.return_value=0
                worker.returncode=0
                w.guard('test')
                self.assertFalse(arm.exists())
                self.assertTrue((folder/'failure.json').exists())
                w.guard('test')
                self.assertEqual(launch.call_count,2)


if __name__=='__main__':
    unittest.main()
