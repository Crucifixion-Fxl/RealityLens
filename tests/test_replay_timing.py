import unittest

from realitylens.runtime.timing import chunk_timings, window_timings


class ReplayTimingTests(unittest.TestCase):
    def test_variable_window_lengths_and_warmup(self):
        windows = [
            dict(frames=n, frontend_ms=10, enc_ms=10, denoise_ms=30, dec_ms=10, e2e_ms=elapsed)
            for n, elapsed in [(17, 2400), (16, 512), (4, 160)]
        ]
        summary = window_timings(windows, 37, 4)
        self.assertEqual(summary["first_window_latency_ms"], 2400)
        self.assertEqual(summary["steady_ms_per_frame"]["total"], 36)
        self.assertEqual(summary["steady_fps"], 27.78)
        self.assertEqual(summary["wall_fps"], 9.25)

    def test_one_chunk_clip_has_finite_fps(self):
        summary = chunk_timings([dict(frames=1, e2e_ms=250)], 1, 0.5)
        self.assertEqual(summary["steady_fps"], 4)
        self.assertEqual(summary["wall_fps"], 2)
