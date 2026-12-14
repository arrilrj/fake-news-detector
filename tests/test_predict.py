import tempfile
import unittest
from pathlib import Path

from src import predict as predict_module
from src.load_data import load_dataset
from src.train import train_and_save

FAKE_TEXT = (
    "SHOCKING!!! The elites are HIDING the truth about the new budget and they do not want you to know. "
    "Share this before they DELETE it because insiders say this is the cover-up of the century!!!"
)
REAL_TEXT = (
    "The finance ministry said on Tuesday that the transport budget will be reviewed over the coming months, "
    "according to a statement released to reporters. An official told journalists the figures are still being finalized."
)


class PredictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.model_dir = Path(cls.tmp.name)
        train_and_save(load_dataset(), model_dir=cls.model_dir, verbose=False)

    @classmethod
    def tearDownClass(cls):
        predict_module.clear_cache()
        cls.tmp.cleanup()

    def test_result_has_expected_keys(self):
        result = predict_module.predict(FAKE_TEXT, model_dir=self.model_dir)
        for key in ("verdict", "label", "confidence", "fake_words", "real_words"):
            self.assertIn(key, result)

    def test_sensational_text_is_flagged_fake(self):
        result = predict_module.predict(FAKE_TEXT, model_dir=self.model_dir)
        self.assertEqual(result["label"], "fake")

    def test_measured_text_is_flagged_real(self):
        result = predict_module.predict(REAL_TEXT, model_dir=self.model_dir)
        self.assertEqual(result["label"], "real")

    def test_short_text_is_rejected(self):
        with self.assertRaises(ValueError):
            predict_module.predict("too short", model_dir=self.model_dir)

    def test_missing_model_gives_clear_error(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(FileNotFoundError):
                predict_module.predict(FAKE_TEXT, model_dir=Path(empty))


if __name__ == "__main__":
    unittest.main()
