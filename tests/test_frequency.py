"""Check the v2 grid independently of any generated files."""
import unittest

import numpy as np

from src.data import frequency as grid


class FrequencyGrid(unittest.TestCase):
    def test_three_grids(self):
        self.assertEqual((grid.SWEEP_HZ.size, grid.PILOT_HZ.size, grid.OUTPUT_HZ.size),
                         (46401, 1857, 928))
        np.testing.assert_array_equal(grid.SWEEP_HZ[::25], grid.PILOT_HZ)
        np.testing.assert_array_equal(grid.PILOT_HZ[:-1:2], grid.OUTPUT_HZ)
        np.testing.assert_array_equal(grid.OUTPUT_HZ, 1_000_000 + 31_250 * np.arange(928))
        np.testing.assert_array_equal(grid.OUTPUT_BINS, np.arange(64, 1919, 2))
        self.assertEqual(grid.PILOT_HZ[-1], 30_000_000)
        self.assertEqual(grid.OUTPUT_HZ[-1], 29_968_750)

    def test_wrong_export(self):
        hz = grid.OUTPUT_HZ
        swapped = hz.copy()
        swapped[[10, 11]] = swapped[[11, 10]]
        for wrong in (grid.SWEEP_HZ, grid.PILOT_HZ, grid.PILOT_HZ[::2],
                      hz + 15_625, swapped, np.linspace(1e6, 30e6, 928)):
            with self.subTest(size=len(wrong)), self.assertRaisesRegex(ValueError, "freq_hz"):
                grid.check_observation_grid(dict(freq_hz=wrong, bin_zero_based=grid.OUTPUT_BINS))
        with self.assertRaisesRegex(ValueError, "bin_zero_based"):
            grid.check_observation_grid(dict(freq_hz=hz, bin_zero_based=grid.OUTPUT_BINS + 1))

    def test_matlab_selection(self):
        rows = np.arange(1, 1856, 2)
        grid.check_generalization_grid(dict(f=grid.PILOT_HZ, rows=rows))
        for wrong in (rows - 1, rows + 0.25, rows[::-1]):
            with self.assertRaisesRegex(ValueError, "rows"):
                grid.check_generalization_grid(dict(f=grid.PILOT_HZ, rows=wrong))
        damaged = grid.PILOT_HZ.copy()
        damaged[-1] -= 1  # The last pilot is not in the exported subset.
        with self.assertRaisesRegex(ValueError, "pilot"):
            grid.check_generalization_grid(dict(f=damaged, rows=rows))

    def test_metadata(self):
        meta = dict(model="layered_v2", sample_rate_hz=64e6, fft_size=4096, num_symbols=32,
                    active_ofdm_bins=1857, active_bin_range_zero_based=[64, 1920],
                    frequency_range_hz=[1e6, 29_968_750], frequency_step_hz=31250,
                    data_shape=[928, 600])
        grid.check_metadata(meta)
        for key, wrong in (("frequency_step_hz", 625), ("active_ofdm_bins", 928),
                           ("frequency_range_hz", [1e6, 30e6]), ("model", "layered_v1"),
                           ("num_symbols", 8)):
            with self.assertRaisesRegex(ValueError, key):
                grid.check_metadata({**meta, key: wrong})
