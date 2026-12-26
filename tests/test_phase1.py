import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from credit_risk.data.loader import load_csv
from credit_risk.data.splitting import stratified_split
from credit_risk.data.validation import audit_dataset, remove_exact_duplicates, validate_binary_target
from credit_risk.preprocessing.features import add_ratios
from credit_risk.preprocessing.pipeline import build_preprocessor, infer_feature_types


class PhaseOneTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "income": [10.0, 20.0, None, 40.0, 50.0, 60.0, 70.0, 80.0],
            "debt": [2.0, 5.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0],
            "employment": ["a", "b", "a", None, "b", "a", "b", "a"],
            "risk": ["good", "bad"] * 4,
        })

    def test_load_csv_and_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            self.frame.to_csv(path, index=False)
            self.assertEqual(load_csv(path).shape, self.frame.shape)
            with self.assertRaises(FileNotFoundError):
                load_csv(Path(directory) / "absent.csv")

    def test_target_mapping_is_explicit_and_validated(self):
        encoded = validate_binary_target(self.frame, "risk", "bad")
        self.assertEqual(encoded.tolist(), [0, 1] * 4)
        with self.assertRaises(ValueError):
            validate_binary_target(self.frame, "risk", "unknown")

    def test_audit_and_duplicate_removal(self):
        duplicated = pd.concat([self.frame, self.frame.iloc[[0]]], ignore_index=True)
        self.assertEqual(audit_dataset(duplicated, "risk")["duplicate_rows"], 1)
        self.assertEqual(len(remove_exact_duplicates(duplicated)), len(self.frame))

    def test_ratios_require_declared_existing_source_columns(self):
        result = add_ratios(self.frame, {"debt_income": ("debt", "income")})
        self.assertAlmostEqual(result.loc[0, "debt_income"], 0.2)
        with self.assertRaises(ValueError):
            add_ratios(self.frame, {"unsupported": ("debt", "unknown")})

    def test_preprocessor_fits_and_transforms_mixed_missing_data(self):
        X = self.frame.drop(columns="risk")
        numeric, categorical = infer_feature_types(X)
        prep = build_preprocessor(numeric, categorical)
        matrix = prep.fit_transform(X.iloc[:6])
        self.assertEqual(matrix.shape[0], 6)
        self.assertGreater(matrix.shape[1], 0)
        self.assertEqual(prep.transform(X.iloc[6:]).shape[0], 2)

    def test_stratified_split_is_repeatable(self):
        X = self.frame.drop(columns="risk")
        y = validate_binary_target(self.frame, "risk", "bad")
        first = stratified_split(X, y, test_size=0.25, random_seed=9)
        second = stratified_split(X, y, test_size=0.25, random_seed=9)
        self.assertEqual(first[0].index.tolist(), second[0].index.tolist())
        self.assertAlmostEqual(first[3].mean(), y.mean())


if __name__ == "__main__":
    unittest.main()
