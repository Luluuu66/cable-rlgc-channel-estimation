"""Frequency axes of the frozen healthy v2 experiment, all in Hz."""
import numpy as np

SAMPLE_RATE_HZ = 64_000_000
FFT_SIZE = 4096
STEP_HZ = SAMPLE_RATE_HZ // FFT_SIZE
SWEEP_HZ = np.arange(1_000_000, 30_000_001, 625)
PILOT_BINS = np.arange(64, 1921)
PILOT_HZ = PILOT_BINS * STEP_HZ
# MATLAB exports 64:2:1918. Including bin 1920 would give 929 points.
OUTPUT_ROWS = np.arange(0, PILOT_BINS.size - 1, 2)
OUTPUT_BINS = PILOT_BINS[OUTPUT_ROWS]
OUTPUT_HZ = PILOT_HZ[OUTPUT_ROWS]


def require_axis(actual, expected, name):
    """Compare all coordinates, including shape, order and both endpoints."""
    values = np.asarray(actual)
    if values.shape != expected.shape:
        raise ValueError(f"{name}: expected shape {expected.shape}, got {values.shape}")
    if not np.array_equal(values, expected):
        i = np.flatnonzero(values != expected)[0]
        raise ValueError(f"{name}[{i}]: expected {expected[i]}, got {values[i]}")


def check_observation_grid(data):
    require_axis(data["freq_hz"], OUTPUT_HZ, "v2 freq_hz")
    require_axis(data["bin_zero_based"], OUTPUT_BINS, "v2 bin_zero_based")


def check_generalization_grid(data):
    require_axis(data["f"], PILOT_HZ, "v2 pilot Hz")
    # Validate before any integer conversion or indexing of MATLAB's 1-based rows.
    require_axis(data["rows"], OUTPUT_ROWS + 1, "v2 MATLAB rows")


def check_metadata(meta):
    expected = {
        "model": "layered_v2",
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "fft_size": FFT_SIZE,
        "num_symbols": 32,
        "active_ofdm_bins": PILOT_BINS.size,
        "active_bin_range_zero_based": PILOT_BINS[[0, -1]].tolist(),
        "frequency_range_hz": OUTPUT_HZ[[0, -1]].tolist(),
        "frequency_step_hz": int(OUTPUT_HZ[1] - OUTPUT_HZ[0]),
        "data_shape": [OUTPUT_HZ.size, 600],
    }
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"v2 validation.json {key}: expected {value}, got {meta.get(key)}")
