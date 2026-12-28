import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from training.idv2v.normal_assets import normal_assets


class NormalAssetsTest(unittest.TestCase):
    def test_missing_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "IDV2V_DSINE_ROOT"):
                normal_assets()

    def test_checkout_and_checkpoint_are_required(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            weights = root / "weights.pt"
            with patch.dict(os.environ, IDV2V_DSINE_ROOT=str(root),
                            IDV2V_DSINE_WEIGHTS=str(weights)):
                with self.assertRaisesRegex(FileNotFoundError, "ROOT"):
                    normal_assets()
                for file in (
                    "models/dsine/v02.py", "models/dsine/submodules.py",
                    "models/conv_encoder_decoder/submodules.py",
                    "utils/projection.py", "utils/rotation.py",
                ):
                    (root / file).parent.mkdir(parents=True, exist_ok=True)
                    (root / file).touch()
                with self.assertRaisesRegex(FileNotFoundError, "WEIGHTS"):
                    normal_assets()
                weights.touch()
                self.assertEqual(normal_assets(), (root, weights))
