import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from training.idv2v import csv_dataset, pipeline
from workflow import run


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg"
)
class VideoPipelineTest(unittest.TestCase):
    def test_nested_media_to_manifest(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            raw = directory / "raw"
            for name, color in (("first", "red"), ("second", "green")):
                folder = raw / name / "camera"
                folder.mkdir(parents=True)
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color={color}:s=160x96:r=12:d=7",
                        "-c:v",
                        "libx264",
                        "-threads",
                        "1",
                        str(folder / "same-name.MP4"),
                    ],
                    check=True,
                )
            cfg = json.loads(
                (Path(__file__).resolve().parents[1] / "config.json").read_text()
            )
            cfg.update(dataset_root="raw", output_root="results", model_assets="assets")
            cfg["clips"]["long_edge"] = 128
            file = directory / "config.json"
            file.write_text(json.dumps(cfg))
            run(file, "scan")
            self.assertFalse((directory / "results").exists())
            run(file, "prepare")
            run(file, "prepare")
            (root,) = (directory / "results").iterdir()
            with pipeline.database(root) as database:
                rows = pipeline.prepared_records(database)
            self.assertEqual(len(rows), 2)
            for row in rows:
                clip = Path(row["clip"])
                video = root / "clips" / clip
                meta, duration = pipeline.probe(video)
                self.assertEqual(meta["width"], 128)
                self.assertAlmostEqual(duration, 7, places=1)
                # Inject the annotation stage's disk interface for CPU-only testing.
                annotation = root / "annotations/clips" / clip.with_suffix("")
                for name, value in (
                    (
                        "qwen.json",
                        {"status": "completed", "analysis": {"caption": "A test clip"}},
                    ),
                    ("sam-status.json", {"status": "completed"}),
                    ("qc.json", {"structural_status": "passed"}),
                ):
                    pipeline.atomic(
                        annotation / name, {**value, "source_sha256": row["sha256"]}
                    )
                pipeline.atomic(
                    annotation / "sam/shot-000/concept-00.json", {"status": "completed"}
                )
                pipeline.atomic(
                    root / "annotations/preflight" / clip.with_suffix(".json"),
                    {"sha256": row["sha256"], "decoded_frames": 84, "video": meta},
                )
            run(file, "freeze")
            frozen = csv_dataset.load_rows(root)
            self.assertEqual(len(frozen), 2)
            self.assertEqual(
                set(csv_dataset.splits(frozen).values()), {"train", "validation"}
            )

    def test_disallow_output_inside_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "raw").mkdir()
            file = root / "settings.json"
            file.write_text(
                json.dumps(
                    {
                        "dataset_root": "raw",
                        "output_root": "raw/runs",
                        "model_assets": "assets",
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "separate"):
                run(file, "scan")


class ModelAdapterTest(unittest.TestCase):
    def test_model_selection_and_legacy_run_identity(self):
        import sys
        from types import SimpleNamespace

        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            data = base / "videos"
            data.mkdir()
            (data / "sample.mp4").write_bytes(b"discovery only")
            cfg = json.loads(
                (Path(__file__).resolve().parents[1] / "config.json").read_text()
            )
            cfg.update(dataset_root="videos", output_root="runs", model_assets="assets")
            path = base / "config.json"
            path.write_text(json.dumps(cfg))
            with mock.patch("model_adapters.wan_vace.prepare_models") as download:
                run(path, "models")
                cfg["model"].pop("adapter")
                cfg["model"]["backend"] = "backends.wan"
                path.write_text(json.dumps(cfg))
                run(path, "models")
                self.assertEqual(download.call_count, 2)
                self.assertEqual(len(list((base / "runs").iterdir())), 1)

            cfg["model"] = {"adapter": "alternate_model"}
            path.write_text(json.dumps(cfg))
            other = SimpleNamespace(prepare_models=mock.Mock())
            with mock.patch.dict(sys.modules, alternate_model=other):
                run(path, "models")
            other.prepare_models.assert_called_once_with(
                (base / "assets").resolve(), cfg["model"]
            )


if __name__ == "__main__":
    unittest.main()
