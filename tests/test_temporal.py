"""Invariants shared by live replay, sequence verification and training data preparation."""
import unittest

from realitylens.temporal import (
    chunk_ticks,
    cutoff_tick,
    emitted_frame_slice,
    num_chunks,
    source_ticks,
    streaming_window_plan,
)


class TemporalTests(unittest.TestCase):
    def test_sampling_and_padding(self):
        cases = {
            "buffered": ([1, 2, 3, 4], [5, 6, 6, 6], 4),
            "half": ([1, 1, 3, 3], [5, 5, 6, 6], 3),
            "held": ([1, 1, 1, 1], [5, 5, 5, 5], 1),
        }
        for mode, (full, tail, cutoff) in cases.items():
            with self.subTest(mode=mode):
                self.assertEqual(source_ticks(0, 7, mode), [0])
                self.assertEqual(source_ticks(1, 7, mode), full)
                self.assertEqual(source_ticks(2, 7, mode), tail)
                self.assertEqual(cutoff_tick(1, mode), cutoff)

    def test_overlapping_windows_emit_every_requested_frame_once(self):
        for frame_count in (1, 2, 5, 16, 17, 18, 33, 65, 197):
            seen = []
            for start, end, emit_from in streaming_window_plan(num_chunks(frame_count)):
                self.assertLessEqual(start, emit_from)
                wanted = [t for p in range(emit_from, end) for t in chunk_ticks(p) if t < frame_count]
                destination = emitted_frame_slice(emit_from, end, frame_count)
                self.assertEqual(list(range(destination.start, destination.stop)), wanted)
                seen.extend(wanted)
            self.assertEqual(seen, list(range(frame_count)))

    def test_window_must_advance(self):
        with self.assertRaises(ValueError):
            streaming_window_plan(6, win_latents=1, overlap_latents=1)
