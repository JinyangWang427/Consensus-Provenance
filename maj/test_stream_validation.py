"""Regression tests that require neither network access nor populated answer pools.

Run from the repository root with python3 -B -m unittest maj.test_stream_validation.
"""
import unittest
from math import inf, nan

import numpy as np

from . import interval, mean_interval, mixture, price_online, score, screen, uncertainty
from .open_baseline import Engine, full_score


def reader(rows, reusable=False):
    records = iter(rows)
    if not reusable:
        return records.__next__
    buffer = [None]*3

    def read():
        buffer[:] = next(records)
        return buffer
    return read


def engine():
    """Exercise the real billing paths with a fixed, dependency-free stop callback."""
    class Always:
        def should_stop(self, answers, **kwargs):
            return dict(stop=True, most_common=answers[0])
    stub = Engine.__new__(Engine)
    stub.methods = ('full', 'asc95')
    stub.adaptive = {'asc95': Always()}
    stub.margin = stub.fixed = Always()
    stub.repeat = {}
    return stub


def rng():
    return np.random.default_rng(72)


class StreamValidation(unittest.TestCase):
    def test_reject_invalid_observations_including_early_hits(self):
        for bad in ((-.2, 0, 1), (0.2, 0, 1), (nan, 0, 1), (-2, 0, 1), (-1, 1, 1),
                    (0, .5, 1), (0, nan, 0), (1, 2, 0), (1, [1], 0), (1, np.array([1]), 0),
                    (0, 1, -.2), (0, 1, 1.9), (0, 1, inf), (0, 1, -1), (1, 1, '2')):
            rows = [bad]*32
            calls = (
                lambda: screen.design(*zip(*rows), 16, 'combined'),
                lambda: screen.run(reader(rows)),
                lambda: score.panel(*zip(*rows), 'veto3'),
                lambda: score.run(32, 'veto3', reader(rows), rng(), audit=0.),
                lambda: engine().run('asc95', reader(rows)),
                lambda: full_score(rows),
                lambda: price_online.run(engine(), reader(rows), rng(),
                                         dict(kind='raw', weights={'zero1': 1.})),
            )
            for i, call in enumerate(calls):
                with self.subTest(row=bad, interface=i), self.assertRaises(ValueError):
                    call()

    def test_checkpoint_must_be_integral_before_reading(self):
        for k, length in ((32, 7.5), (31.9, 16), (8, 8), (7, 6)):
            with self.assertRaises(ValueError):
                screen.run(lambda: self.fail('read a slot before validation'), k, length)
        with self.assertRaises(ValueError):
            screen.design([0]*8, [0]*8, [1]*8, 7.1, 'combined')
        with self.assertRaises(ValueError):
            screen.design([0]*8, [0]*8, [1]*7, 7, 'combined')

    def test_valid_scalar_types_and_billing(self):
        for g in (np.bool_(True), np.uint8(1), 1., np.float64(1), True):
            abstain = (np.int16(-1), np.float32(0.), np.uint64(5))
            hit = (np.uint64(2**63+1), g, np.int16(3))
            rows = [abstain]+[hit]*3
            self.assertEqual(screen.run(reader(rows), np.int64(32), np.uint8(16)),
                             (1., 4, 14, True))
            self.assertEqual(full_score(rows), 1.)
        self.assertEqual(screen.run(reader([(-1, False, 0)]*16)), (0., 16, 0, True))

    def test_mutable_callback_with_completed_panel(self):
        rows = [(9, 1., 2), (3, 0., 7)]*16
        pooled = dict(method='pooled', weights={}, full=1.)
        for evaluate in (lambda read: screen.run(read),
                         lambda read: score.run(32, 'veto3', read, rng(), audit=0.),
                         lambda read: engine().run('full', read),
                         lambda read: engine().paired_asc(read, rng(), audit=1.),
                         lambda read: mixture.online(32, read, rng(), pooled),
                         lambda read: uncertainty.observed(32, 'veto3', read, rng())):
            self.assertEqual(evaluate(reader(rows, True)), evaluate(reader(rows)))
        for evaluate in (lambda read: interval.observe(read, rng(), homogeneous=True),
                         lambda read: mean_interval.observe(read, rng())):
            mutable = evaluate(reader(rows, True))
            immutable = evaluate(reader(rows))
            np.testing.assert_array_equal(mutable[1], immutable[1])
            self.assertEqual(mutable[:1]+mutable[2:], immutable[:1]+immutable[2:])
        self.assertEqual(screen.run(reader(rows, True))[1:], (32, 144, False))

    def test_flagged_audit_validates_after_original_stop(self):
        rows = [(2, 1, 7)]*31+[(2, 1, .25)]
        with self.assertRaises(ValueError):
            engine().paired_asc(reader(rows), rng(), audit=1.)


if __name__ == '__main__':
    unittest.main()
