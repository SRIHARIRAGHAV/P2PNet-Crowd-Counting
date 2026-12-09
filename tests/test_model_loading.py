import hashlib
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from inference.device import resolve_device
import predict_video


class ModelLoadingTests(unittest.TestCase):
    def test_release_checkpoint_exists_and_matches_source_checksum(self):
        source = PROJECT_ROOT / "outputs" / "finetuning_jhu" / "run02" / "checkpoints" / "best_mae.pth"
        release = PROJECT_ROOT / "release" / "weights" / "p2pnet_final.pth"
        self.assertTrue(source.is_file())
        self.assertTrue(release.is_file())
        for path in (source, release):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(
                digest,
                "00bc94651f78ebd6a1c0a3d6aa701cf818e1cefa6882f4cb70880a07a92c3109",
            )

    def test_real_release_checkpoint_loads_on_cpu(self):
        device = resolve_device("cpu")
        model = predict_video.load_model(
            PROJECT_ROOT / "release" / "weights" / "p2pnet_final.pth",
            device,
            output_fn=lambda _message: None,
        )
        self.assertEqual(device.type, "cpu")
        self.assertFalse(model.training)

    def test_explicit_cuda_is_controlled_error_when_unavailable(self):
        if __import__("torch").cuda.is_available():
            self.skipTest("CUDA is available in this environment.")
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            resolve_device("cuda")


if __name__ == "__main__":
    unittest.main()
