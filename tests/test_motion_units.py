"""Check physical units and row ordering against public interoperability data."""

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from mocet import get_motion_params

COLS = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]
FIXTURE = Path(__file__).parent / "data/nilearn_motion_fixture.tsv"


def _oracle(raw, degrees=False):
    """Subtract first sample, append last, and negate; angular columns only."""
    result = []
    for row in [*raw, raw[-1]]:
        converted = []
        for k, val in enumerate(row):
            diff = float(raw[0, k] - val)
            converted.append(math.degrees(diff) if degrees and k >= 3 else diff)
        result.append(converted)
    return np.asarray(result)


class MotionUnitTest(unittest.TestCase):
    def setUp(self):
        self.raw = pd.read_csv(FIXTURE, sep="\t")[COLS].fillna(0).to_numpy()
        self.assertGreater(len(self.raw), 3)

    def test_fmriprep_translations_stay_millimetres(self):
        got = get_motion_params(FIXTURE, use_mm_deg=True)
        np.testing.assert_allclose(got[:, :3], _oracle(self.raw, True)[:, :3])

    def test_fmriprep_rotations_are_degrees_for_every_timepoint(self):
        got = get_motion_params(FIXTURE, use_mm_deg=True)
        np.testing.assert_allclose(got[:, 3:], _oracle(self.raw, True)[:, 3:])

    def test_default_units_and_full_row_order_preserved(self):
        got = get_motion_params(FIXTURE)
        np.testing.assert_allclose(got, _oracle(self.raw))
        self.assertEqual(got.shape, (len(self.raw) + 1, 6))

    def test_repeat_last_sample_and_zero_reference_preserved(self):
        got = get_motion_params(FIXTURE, use_mm_deg=True)
        np.testing.assert_array_equal(got[-1], got[-2])
        np.testing.assert_array_equal(got[0], np.zeros(6))

    def test_fsl_branch_unchanged(self):
        # FSL format orders rotations before translations; source is the
        # same fixture rewritten in that format, not a separate measurement.
        with tempfile.TemporaryDirectory() as tmp:
            par = Path(tmp) / "motion.par"
            np.savetxt(par, self.raw[:, [3, 4, 5, 0, 1, 2]])
            got = get_motion_params(par, source="fsl", use_mm_deg=False)
            np.testing.assert_allclose(got, self.raw)
            got_deg = get_motion_params(par, source="fsl", use_mm_deg=True)
            expected = self.raw.copy()
            expected[:, 3:] = [[math.degrees(v) for v in row] for row in expected[:, 3:]]
            np.testing.assert_allclose(got_deg, expected)

    def test_expanded_confounds_keep_existing_units(self):
        # Synthetic derived terms; both expanded flags intentionally preserve
        # the existing units, which are outside the six-column correction.
        df = pd.DataFrame(self.raw, columns=COLS)
        for k in COLS:
            df[k + "_derivative1"] = df[k].diff()
            df[k + "_power2"] = df[k] ** 2
            df[k + "_derivative1_power2"] = df[k + "_derivative1"] ** 2
        with tempfile.TemporaryDirectory() as tmp:
            expanded = Path(tmp) / "expanded.tsv"
            df.to_csv(expanded, sep="\t", index=False)
            default = get_motion_params(expanded, large_motion_params=True)
            selected = get_motion_params(expanded, large_motion_params=True, use_mm_deg=True)
            np.testing.assert_allclose(selected, default)
            self.assertEqual(default.shape[1], 24)


if __name__ == "__main__":
    unittest.main()
