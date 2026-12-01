"""Quickly prepare, train, and evaluate the tomato YOLOv8 classifier."""

import argparse
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from PrepareYoloDataset import prepare_dataset
from YoloClassifier import YoloClassifier, format_results_report


class _FolderLabelModel:
    names = {0: "Blight", 1: "Healthy", 2: "Septoria"}
    class_indices = {"Blight": 0, "Healthy": 1, "Septoria": 2}

    def predict(self, source, **kwargs):
        if kwargs.get("device") != "cpu" or kwargs.get("verbose") is not False:
            raise AssertionError("Unexpected prediction options: {}".format(kwargs))
        return [
            SimpleNamespace(
                probs=SimpleNamespace(top1=self.class_indices[Path(path).parent.name])
            )
            for path in source
        ]


class TestYoloResultsReport(unittest.TestCase):
    def test_comparison_variant_reuses_training_settings_and_validation_only(self):
        classifier = YoloClassifier.__new__(YoloClassifier)
        classifier.imgsz = 32
        classifier.batch = 2
        classifier.seed = 37
        classifier.device = "cpu"
        classifier.training_config = {"epochs": 3}
        comparison_record = {"variant": "yolov8s-cls.pt", "accuracy": 0.9}

        with patch("YoloClassifier.YoloClassifier") as classifier_type:
            candidate = classifier_type.return_value
            candidate.evaluate_validation.return_value = comparison_record
            records = classifier.train_validation_comparisons(
                "prepared", ["yolov8s-cls.pt"], project="runs"
            )

        classifier_type.assert_called_once_with(
            weights="yolov8s-cls.pt",
            imgsz=32,
            batch=2,
            seed=37,
            device="cpu",
        )
        candidate.train.assert_called_once_with(
            "prepared",
            epochs=3,
            imgsz=32,
            batch=2,
            seed=37,
            device="cpu",
            project="runs",
            name="tomato-yolo-compare-1",
        )
        candidate.evaluate_validation.assert_called_once_with(
            "prepared", batch=2, device="cpu"
        )
        self.assertEqual(records, [comparison_record])

    def test_evaluation_saves_ordered_report_and_both_confusion_matrices(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "PlantVillage"
            for class_index, folder_name in enumerate(
                (
                    "Tomato___Early_blight",
                    "Tomato___Tomato_healthy",
                    "Tomato___Septoria_leaf_spot",
                )
            ):
                class_dir = source / folder_name
                class_dir.mkdir(parents=True)
                for image_index in range(8):
                    Image.new(
                        "RGB",
                        (32, 32),
                        (class_index * 60, image_index * 10, 100),
                    ).save(class_dir / "leaf_{}.jpg".format(image_index))
            data_dir = prepare_dataset(
                str(source), str(root / "prepared"), seed=37, image_size=32
            )

            classifier = YoloClassifier.__new__(YoloClassifier)
            classifier.model = _FolderLabelModel()
            classifier.weights = "yolov8n-cls.pt"
            classifier.model_variant = "yolov8n-cls.pt"
            classifier.imgsz = 32
            classifier.batch = 2
            classifier.seed = 37
            classifier.device = "cpu"
            classifier.best_weights = root / "best.pt"
            classifier.training_config = {
                "epochs": 1,
                "imgsz": 32,
                "batch": 2,
                "seed": 37,
                "device": "cpu",
            }
            classifier.validation_history = [
                {"epoch": 1, "accuracy": 1.0, "macro_f1": 1.0}
            ]
            classifier.validation_comparisons = [
                {
                    "variant": "yolov8s-cls.pt",
                    "weights": "yolov8s-cls.pt",
                    "best_weights": "runs/classify/compare/weights/best.pt",
                    "epochs": 2,
                    "imgsz": 32,
                    "batch": 2,
                    "seed": 37,
                    "history": [
                        {"epoch": 1, "accuracy": 0.9, "macro_f1": 0.89},
                        {"epoch": 2, "accuracy": 0.95, "macro_f1": 0.94},
                    ],
                    "best_epoch": 2,
                    "accuracy": 0.95,
                    "macro_f1": 0.94,
                    "macro_precision": 0.95,
                    "macro_recall": 0.95,
                }
            ]
            output_dir = root / "results"

            report = classifier.evaluate(
                str(data_dir), output_dir=str(output_dir), batch=2, device="cpu"
            )

            text = format_results_report(report)
            section_positions = [
                text.index(section)
                for section in (
                    "1. Input Shape",
                    "2. Class Sizes",
                    "3. Dataset Splits",
                    "4. Validation Results",
                    "5. Final Test Set Results",
                )
            ]
            self.assertEqual(section_positions, sorted(section_positions))
            self.assertEqual(report["input_shape"], [24, 32, 32, 3])
            self.assertEqual(report["final_test"]["accuracy"], 1.0)
            self.assertEqual(
                report["model_configuration"]["variants_tested"],
                ["yolov8n-cls.pt", "yolov8s-cls.pt"],
            )
            self.assertIn("yolov8s-cls.pt", text)
            self.assertIn("Best validation checkpoint comparison", text)
            self.assertTrue((output_dir / "yolo_results.txt").is_file())
            self.assertTrue((output_dir / "yolo_results.json").is_file())
            self.assertTrue((output_dir / "confusion_matrix.png").is_file())
            self.assertTrue((output_dir / "binary_confusion_matrix.png").is_file())
            with (output_dir / "yolo_results.json").open(
                "r", encoding="utf-8"
            ) as file:
                saved_report = json.load(file)
            self.assertEqual(saved_report["validation"]["best_epoch"], 1)
            self.assertEqual(
                saved_report["validation"]["comparisons"][1]["macro_f1"],
                0.94,
            )
            self.assertEqual(
                saved_report["final_test"]["binary_healthy_vs_diseased"]["accuracy"],
                1.0,
            )


def main():
    repository_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default=str(repository_dir / "PlantVillage.zip"),
        help="PlantVillage ZIP archive or extracted folder",
    )
    parser.add_argument("--data-dir", default=str(repository_dir / "yolo_dataset"))
    parser.add_argument("--output-dir", default=str(repository_dir / "visualisations"))
    parser.add_argument(
        "--weights",
        default="yolov8n-cls.pt",
        help="Ultralytics classification checkpoint or model variant",
    )
    parser.add_argument("--split-manifest", help="Reuse a previous split_manifest.csv")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--compare-weights",
        nargs="+",
        default=[],
        help=(
            "Optional extra YOLO weights to train and compare on the same "
            "validation split, e.g. yolov8s-cls.pt"
        ),
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, or a CUDA device such as 0")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing prepared dataset")
    args = parser.parse_args()

    data_dir = prepare_dataset(
        args.source,
        args.data_dir,
        seed=args.seed,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        image_size=args.imgsz,
        split_manifest=args.split_manifest,
        overwrite=args.overwrite,
    )
    classifier = YoloClassifier(
        weights=args.weights,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        device=args.device,
    )
    classifier.train(
        str(data_dir),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        device=args.device,
    )
    if args.compare_weights:
        classifier.train_validation_comparisons(
            str(data_dir), args.compare_weights
        )

    report = classifier.evaluate(
        str(data_dir),
        output_dir=args.output_dir,
        batch=args.batch,
        device=args.device,
    )
    print(format_results_report(report))


if __name__ == "__main__":
    main()
