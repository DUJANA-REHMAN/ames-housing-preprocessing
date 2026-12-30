"""Small failure demonstrations using invented rows. No access to Kaggle required."""
import unittest

import numpy as np
import pandas as pd

from verify import MEASURES, check_flags, check_measures, check_pair, duplicates


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.raw = pd.DataFrame({"SalePrice": [10, 25, 60]})
        self.x = pd.DataFrame({"area": [1., 2., 3.]})

    def test_row_alignment(self):
        check_pair(self.x, self.raw.copy(), self.raw, "example")
        with self.assertRaisesRegex(ValueError, "out of order"):
            check_pair(self.x, self.raw.iloc[::-1], self.raw, "example")

    def test_target_exclusion(self):
        with self.assertRaisesRegex(ValueError, "target"):
            check_pair(self.x.assign(SalePrice=self.raw.SalePrice), self.raw, self.raw, "example")

    def test_invalid_numbers(self):
        for bad in (np.nan, np.inf, -np.inf):
            broken = self.x.copy()
            broken.loc[0, "area"] = bad
            with self.assertRaisesRegex(ValueError, "missing or infinite"):
                check_pair(broken, self.raw, self.raw, "example")

    def test_rank_and_resolution(self):
        raw = pd.DataFrame({c: [0, 0, 12, 18] for c in MEASURES})
        self.assertTrue(all(n == 3 for n in check_measures(raw, np.log1p(raw)).values()))
        for broken in ([0, 0, 1, 1], [0, 0, 2, 1]):
            with self.assertRaisesRegex(ValueError, "PoolArea"):
                check_measures(raw, raw.assign(PoolArea=broken))

    def test_structural_absence(self):
        raw = pd.DataFrame({"GarageArea": [0, 200], "GarageCars": [0, 1],
                            "TotalBsmtSF": [350, 0]})
        features = pd.DataFrame({"NoGarage": [1, 0], "NoBasement": [0, 1]})
        for c in ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]:
            features[c + "_example"] = [0, 1]
        for c in ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]:
            features[c + "_example"] = [1, 0]
        self.assertEqual(check_flags(raw, features), {"NoGarage": 1, "NoBasement": 1})
        features.loc[1, "BsmtQual_example"] = 1
        with self.assertRaisesRegex(ValueError, "absent structure"):
            check_flags(raw, features)

    def test_binary_coincidences_are_reported(self):
        flags = pd.DataFrame({"a": [0, 0, 1], "b": [0, 0, 1], "c": [1, 0, 0]})
        self.assertEqual(duplicates(flags), [["a", "b"]])
        self.assertEqual(len(flags.columns), 3)


if __name__ == "__main__":
    unittest.main()
