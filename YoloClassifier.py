"""Train and evaluate an Ultralytics YOLOv8 image classifier."""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from PrepareYoloDataset import CLASS_NAMES, summarize_prepared_dataset


REPORT_CLASS_NAMES = ("Healthy", "Blight", "Septoria")


def resolve_device(device: str = "auto") -> str:
    """Resolve auto to CUDA, Apple MPS, or CPU, in that preference order."""
    if device.lower() != "auto":
        return device
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "PyTorch is required to select a device. Install the packages in requirements-yolo.txt."
        ) from error

    if torch.cuda.is_available():
        return "0"
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _sync_device(device: str) -> None:
    import torch

    if device == "mps":
        torch.mps.synchronize()
    elif device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _display_path(path: Optional[Union[str, Path]]) -> Optional[str]:
    if path is None:
        return None
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        return candidate.as_posix()
    resolved = candidate.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _report_metrics(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> Dict[str, Any]:
    from sklearn.metrics import accuracy_score, classification_report

    report = classification_report(
        y_true,
        y_pred,
        labels=list(labels),
        target_names=list(labels),
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in labels
        },
    }


def _save_confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    destination: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    matrix = confusion_matrix(y_true, y_pred, labels=list(labels))
    figure, axis = plt.subplots(figsize=(7, 6))
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=list(labels))
    display.plot(ax=axis, cmap="Blues", colorbar=False, values_format="d")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(str(destination), dpi=160)
    plt.close(figure)


def format_results_report(report: Dict[str, Any]) -> str:
    """Format the saved results report in the same section order as the SVM report."""
    config = report["model_configuration"]
    dataset_splits = report["dataset_splits"]
    validation = report["validation"]
    test_metrics = report["final_test"]
    lines = [
        "1. Input Shape & Model Configuration",
        "Total dataset image tensor shape (RGB): {}".format(
            tuple(report["input_shape"])
        ),
        "Model variant(s) tested: {}".format(", ".join(config["variants_tested"])),
        "Weights: {}".format(config["weights"]),
        "Best checkpoint: {}".format(config["best_weights"] or "not trained by this run"),
        "Training hyperparameters: epochs={}, imgsz={}, batch={}, seed={}".format(
            config["epochs"], config["imgsz"], config["batch"], config["seed"]
        ),
        "Device: {}".format(config["device"]),
        "",
        "2. Class Sizes",
    ]
    for class_name in REPORT_CLASS_NAMES:
        lines.append("{}: {}".format(class_name, report["class_sizes"][class_name]))

    lines.extend(["", "3. Dataset Splits (seed={})".format(report["dataset_seed"])])
    for split_name in ("train", "val", "test"):
        split = dataset_splits[split_name]
        display_name = "Validation" if split_name == "val" else split_name.title()
        lines.append(
            "{}: {} images ({:.2f}%)".format(
                display_name, split["count"], split["percentage"]
            )
        )

    lines.extend(
        [
            "",
            "4. Validation Results",
            "Per-epoch metrics (best checkpoint selected by validation accuracy):",
            "{:<24} {:>8} {:>12} {:>12}".format(
                "Variant", "Epoch", "Accuracy", "Macro F1"
            ),
        ]
    )
    for comparison in validation["comparisons"]:
        variant_name = comparison["variant"]
        for epoch_metrics in comparison["history"]:
            lines.append(
                "{:<24} {:>8} {:>12.4f} {:>12.4f}".format(
                    variant_name,
                    epoch_metrics["epoch"],
                    epoch_metrics["accuracy"],
                    epoch_metrics["macro_f1"],
                )
            )
    lines.extend(
        [
            "",
            "Best validation checkpoint comparison",
            "{:<24} {:>8} {:>12} {:>12}".format(
                "Variant", "Best epoch", "Accuracy", "Macro F1"
            ),
        ]
    )
    for comparison in validation["comparisons"]:
        lines.append(
            "{:<24} {:>10} {:>12.4f} {:>12.4f}".format(
                comparison["variant"],
                (
                    comparison["best_epoch"]
                    if comparison["best_epoch"] is not None
                    else "n/a"
                ),
                comparison["accuracy"],
                comparison["macro_f1"],
            )
        )
    if validation["best_epoch"] is None:
        lines.append("Best validation checkpoint metrics: unavailable (no training history).")
    else:
        lines.extend(
            [
                "Best checkpoint epoch: {}".format(validation["best_epoch"]),
                "Best validation accuracy: {:.4f}".format(validation["best_accuracy"]),
                "Best validation macro precision / recall / F1: {:.4f} / {:.4f} / {:.4f}".format(
                    validation["best_metrics"]["macro_precision"],
                    validation["best_metrics"]["macro_recall"],
                    validation["best_metrics"]["macro_f1"],
                ),
            ]
        )

    lines.extend(
        [
            "",
            "5. Final Test Set Results",
            "Test images: {}".format(test_metrics["test_images"]),
            "Test accuracy: {:.4f}".format(test_metrics["accuracy"]),
            "Test macro precision / recall / F1: {:.4f} / {:.4f} / {:.4f}".format(
                test_metrics["macro_precision"],
                test_metrics["macro_recall"],
                test_metrics["macro_f1"],
            ),
            "",
            "Per-class test metrics",
            "{:<12} {:>11} {:>11} {:>11} {:>10}".format(
                "Class", "Precision", "Recall", "F1-score", "Support"
            ),
        ]
    )
    for class_name in REPORT_CLASS_NAMES:
        scores = test_metrics["per_class"][class_name]
        lines.append(
            "{:<12} {:>11.4f} {:>11.4f} {:>11.4f} {:>10}".format(
                class_name,
                scores["precision"],
                scores["recall"],
                scores["f1"],
                scores["support"],
            )
        )

    binary_metrics = test_metrics["binary_healthy_vs_diseased"]
    lines.extend(
        [
            "",
            "Binary Healthy vs Diseased test metrics",
            "Accuracy: {:.4f}".format(binary_metrics["accuracy"]),
            "Macro precision / recall / F1: {:.4f} / {:.4f} / {:.4f}".format(
                binary_metrics["macro_precision"],
                binary_metrics["macro_recall"],
                binary_metrics["macro_f1"],
            ),
            "{:<12} {:>11} {:>11} {:>11} {:>10}".format(
                "Class", "Precision", "Recall", "F1-score", "Support"
            ),
        ]
    )
    for class_name in ("Healthy", "Diseased"):
        scores = binary_metrics["per_class"][class_name]
        lines.append(
            "{:<12} {:>11.4f} {:>11.4f} {:>11.4f} {:>10}".format(
                class_name,
                scores["precision"],
                scores["recall"],
                scores["f1"],
                scores["support"],
            )
        )
    lines.extend(
        [
            "Average inference time: {:.3f} ms/image".format(
                test_metrics["inference_ms_per_image"]
            ),
            "Three-class confusion matrix: {}".format(
                report["artifacts"]["confusion_matrix_png"]
            ),
            "Binary confusion matrix: {}".format(
                report["artifacts"]["binary_confusion_matrix_png"]
            ),
            "Readable report: {}".format(report["artifacts"]["text_report"]),
            "JSON report: {}".format(report["artifacts"]["json_report"]),
        ]
    )
    return "\n".join(lines)


class YoloClassifier:
    def __init__(
        self,
        weights: str = "yolov8n-cls.pt",
        imgsz: int = 224,
        batch: int = 16,
        seed: int = 42,
        device: str = "auto",
    ) -> None:
        if imgsz <= 0 or batch <= 0:
            raise ValueError("imgsz and batch must be positive.")
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "Ultralytics is required. Install the packages in requirements-yolo.txt."
            ) from error

        self.weights = weights
        self.model_variant = Path(weights).name
        self.imgsz = imgsz
        self.batch = batch
        self.seed = seed
        self.device = resolve_device(device)
        self.model = YOLO(weights)
        self.validation_history: List[Dict[str, Any]] = []
        self.validation_comparisons: List[Dict[str, Any]] = []
        self.best_weights: Optional[Path] = None
        self.training_config: Dict[str, Any] = {
            "epochs": None,
            "imgsz": imgsz,
            "batch": batch,
            "seed": seed,
            "device": self.device,
        }

    def train(
        self,
        data_dir: str,
        epochs: int = 50,
        imgsz: Optional[int] = None,
        batch: Optional[int] = None,
        seed: Optional[int] = None,
        device: Optional[str] = None,
        project: Optional[str] = None,
        name: str = "tomato-yolov8n-cls",
    ) -> Path:
        data_path = Path(data_dir).expanduser().resolve()
        if not (data_path / "train").is_dir() or not (data_path / "val").is_dir():
            raise ValueError("Dataset must contain train/ and val/ class folders: {}".format(data_path))
        if epochs <= 0:
            raise ValueError("epochs must be positive.")
        training_imgsz = self.imgsz if imgsz is None else imgsz
        training_batch = self.batch if batch is None else batch
        if training_imgsz <= 0 or training_batch <= 0:
            raise ValueError("imgsz and batch must be positive.")

        train_device = resolve_device(device) if device is not None else self.device
        training_seed = self.seed if seed is None else seed
        summarize_prepared_dataset(str(data_path), training_imgsz)
        self.validation_history = []

        def record_validation_epoch(trainer: Any) -> None:
            epoch_number = int(trainer.epoch) + 1
            if epoch_number > epochs:
                return
            if self.validation_history and epoch_number <= self.validation_history[-1]["epoch"]:
                if epoch_number == self.validation_history[-1]["epoch"]:
                    return
                raise RuntimeError("Ultralytics reported validation epochs out of order.")

            validator = getattr(trainer, "validator", None)
            targets = getattr(validator, "targets", None)
            predictions = getattr(validator, "pred", None)
            if not targets or not predictions:
                raise RuntimeError(
                    "Ultralytics did not provide validation predictions at epoch end."
                )

            names = validator.names
            target_indices = [
                int(value)
                for batch_targets in targets
                for value in batch_targets.reshape(-1).tolist()
            ]
            prediction_indices = [
                int(row[0])
                for batch_predictions in predictions
                for row in batch_predictions.tolist()
            ]
            if len(target_indices) != len(prediction_indices):
                raise RuntimeError(
                    "Validation targets and predictions have different lengths."
                )
            if isinstance(names, dict):
                y_true = [str(names[index]) for index in target_indices]
                y_pred = [str(names[index]) for index in prediction_indices]
            else:
                y_true = [str(names[index]) for index in target_indices]
                y_pred = [str(names[index]) for index in prediction_indices]

            epoch_metrics = _report_metrics(y_true, y_pred, REPORT_CLASS_NAMES)
            self.validation_history.append(
                {
                    "epoch": epoch_number,
                    "accuracy": epoch_metrics["accuracy"],
                    "macro_f1": epoch_metrics["macro_f1"],
                }
            )

        self.model.add_callback("on_fit_epoch_end", record_validation_epoch)
        self.model.train(
            data=str(data_path),
            epochs=epochs,
            imgsz=training_imgsz,
            batch=training_batch,
            seed=training_seed,
            device=train_device,
            project=project,
            name=name,
            val=True,
        )
        trainer = getattr(self.model, "trainer", None)
        save_dir = Path(trainer.save_dir) if trainer is not None else Path(project) / name
        best_weights = save_dir / "weights" / "best.pt"
        if not best_weights.is_file():
            raise FileNotFoundError("Training completed without creating {}".format(best_weights))
        if not self.validation_history:
            raise RuntimeError("Training completed without recording validation metrics.")

        from ultralytics import YOLO

        self.model = YOLO(str(best_weights))
        self.device = train_device
        self.imgsz = training_imgsz
        self.batch = training_batch
        self.seed = training_seed
        self.best_weights = best_weights
        self.training_config = {
            "epochs": epochs,
            "imgsz": training_imgsz,
            "batch": training_batch,
            "seed": training_seed,
            "device": train_device,
        }
        return best_weights

    def evaluate_validation(
        self,
        data_dir: str,
        batch: Optional[int] = None,
        device: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate this trained model on validation only, for fair model comparison."""
        data_path = Path(data_dir).expanduser().resolve()
        predict_device = resolve_device(device) if device is not None else self.device
        batch_size = self.batch if batch is None else batch
        if batch_size <= 0:
            raise ValueError("batch must be positive.")
        validation_true, validation_pred, _ = self._predict_split(
            data_path, "val", batch_size, predict_device, measure_time=False
        )
        metrics = _report_metrics(
            validation_true, validation_pred, REPORT_CLASS_NAMES
        )
        best_epoch_metrics = (
            max(self.validation_history, key=lambda epoch: epoch["accuracy"])
            if self.validation_history
            else None
        )
        return {
            "variant": self.model_variant,
            "weights": _display_path(self.weights),
            "best_weights": _display_path(self.best_weights),
            "epochs": self.training_config["epochs"],
            "imgsz": self.imgsz,
            "batch": batch_size,
            "seed": self.seed,
            "history": self.validation_history,
            "best_epoch": (
                best_epoch_metrics["epoch"] if best_epoch_metrics else None
            ),
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
        }

    def train_validation_comparisons(
        self,
        data_dir: str,
        weights: Sequence[str],
        project: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Train optional weight variants on the same train/val split as this run."""
        epochs = self.training_config["epochs"]
        if epochs is None:
            raise RuntimeError("Train the primary model before training comparisons.")

        self.validation_comparisons = []
        for index, candidate_weights in enumerate(weights, start=1):
            candidate = YoloClassifier(
                weights=candidate_weights,
                imgsz=self.imgsz,
                batch=self.batch,
                seed=self.seed,
                device=self.device,
            )
            candidate.train(
                data_dir,
                epochs=epochs,
                imgsz=self.imgsz,
                batch=self.batch,
                seed=self.seed,
                device=self.device,
                project=project,
                name="tomato-yolo-compare-{}".format(index),
            )
            self.validation_comparisons.append(
                candidate.evaluate_validation(
                    data_dir, batch=self.batch, device=self.device
                )
            )
        return self.validation_comparisons

    def _class_names(self) -> List[str]:
        names = self.model.names
        if isinstance(names, dict):
            model_classes = [str(names[index]) for index in sorted(names)]
        else:
            model_classes = [str(name) for name in names]
        if set(model_classes) != set(CLASS_NAMES):
            raise ValueError(
                "Model classes {} do not match expected classes {}."
                .format(model_classes, list(CLASS_NAMES))
            )
        return model_classes

    def predict(self, image_path: str, device: Optional[str] = None) -> Dict[str, Any]:
        path = Path(image_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError("Image does not exist: {}".format(path))
        predict_device = resolve_device(device) if device is not None else self.device
        results = self.model.predict(
            source=str(path),
            imgsz=self.imgsz,
            device=predict_device,
            verbose=False,
        )
        result = results[0]
        class_names = self._class_names()
        index = int(result.probs.top1)
        confidence = float(result.probs.top1conf)
        probabilities = result.probs.data.tolist()
        return {
            "class": class_names[index],
            "confidence": confidence,
            "probabilities": {
                class_names[class_index]: float(probability)
                for class_index, probability in enumerate(probabilities)
            },
        }

    def _predict_split(
        self,
        data_path: Path,
        split_name: str,
        batch_size: int,
        predict_device: str,
        measure_time: bool,
    ) -> Tuple[List[str], List[str], float]:
        split_dir = data_path / split_name
        if not split_dir.is_dir():
            raise ValueError("Dataset split directory does not exist: {}".format(split_dir))

        image_paths = []
        y_true = []
        for class_name in REPORT_CLASS_NAMES:
            class_dir = split_dir / class_name
            if not class_dir.is_dir():
                raise ValueError("Missing {} class directory: {}".format(split_name, class_dir))
            class_images = sorted(
                path for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in (
                    ".bmp", ".jpeg", ".jpg", ".png"
                )
            )
            if not class_images:
                raise ValueError("No {} images found in {}".format(split_name, class_dir))
            image_paths.extend(class_images)
            y_true.extend([class_name] * len(class_images))

        predictions = []
        elapsed = 0.0
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start:start + batch_size]
            model_classes = self._class_names()
            _sync_device(predict_device)
            started = time.perf_counter()
            results = self.model.predict(
                source=[str(path) for path in batch_paths],
                imgsz=self.imgsz,
                batch=batch_size,
                device=predict_device,
                verbose=False,
            )
            _sync_device(predict_device)
            if len(results) != len(batch_paths):
                raise RuntimeError(
                    "Model returned a different number of predictions than input images."
                )
            predictions.extend(
                model_classes[int(result.probs.top1)]
                for result in results
            )
            if measure_time:
                elapsed += time.perf_counter() - started
        return y_true, predictions, elapsed

    def evaluate(
        self,
        data_dir: str,
        output_dir: str = "visualisations",
        batch: Optional[int] = None,
        device: Optional[str] = None,
    ) -> Dict[str, Any]:
        data_path = Path(data_dir).expanduser().resolve()
        predict_device = resolve_device(device) if device is not None else self.device
        batch_size = self.batch if batch is None else batch
        if batch_size <= 0:
            raise ValueError("batch must be positive.")

        output_path = Path(output_dir).expanduser()
        output_path.mkdir(parents=True, exist_ok=True)
        dataset_summary = summarize_prepared_dataset(str(data_path), self.imgsz)
        validation_true, validation_pred, _ = self._predict_split(
            data_path, "val", batch_size, predict_device, measure_time=False
        )
        validation_metrics = _report_metrics(
            validation_true, validation_pred, REPORT_CLASS_NAMES
        )
        test_true, test_pred, elapsed = self._predict_split(
            data_path, "test", batch_size, predict_device, measure_time=True
        )

        test_metrics = _report_metrics(test_true, test_pred, REPORT_CLASS_NAMES)
        test_metrics["inference_ms_per_image"] = elapsed * 1000.0 / len(test_true)
        test_metrics["test_images"] = len(test_true)
        test_metrics["classes"] = list(REPORT_CLASS_NAMES)

        binary_true = [
            "Healthy" if label == "Healthy" else "Diseased" for label in test_true
        ]
        binary_pred = [
            "Healthy" if label == "Healthy" else "Diseased" for label in test_pred
        ]
        binary_labels = ("Healthy", "Diseased")
        binary_metrics = _report_metrics(binary_true, binary_pred, binary_labels)

        confusion_path = output_path / "confusion_matrix.png"
        _save_confusion_matrix(
            test_true,
            test_pred,
            REPORT_CLASS_NAMES,
            confusion_path,
            "Tomato disease classification (test set)",
        )
        binary_matrix_path = output_path / "binary_confusion_matrix.png"
        _save_confusion_matrix(
            binary_true,
            binary_pred,
            binary_labels,
            binary_matrix_path,
            "Healthy vs Diseased (test set)",
        )

        if self.validation_history:
            best_epoch_metrics = max(
                self.validation_history, key=lambda epoch: epoch["accuracy"]
            )
            best_epoch = best_epoch_metrics["epoch"]
            best_validation_metrics = validation_metrics
        else:
            best_epoch = None
            best_validation_metrics = None

        primary_comparison = {
            "variant": self.model_variant,
            "weights": _display_path(self.weights),
            "best_weights": _display_path(self.best_weights),
            "epochs": self.training_config["epochs"],
            "imgsz": self.imgsz,
            "batch": self.batch,
            "seed": self.seed,
            "history": self.validation_history,
            "best_epoch": best_epoch,
            "accuracy": validation_metrics["accuracy"],
            "macro_f1": validation_metrics["macro_f1"],
            "macro_precision": validation_metrics["macro_precision"],
            "macro_recall": validation_metrics["macro_recall"],
        }
        validation_comparisons = [
            primary_comparison,
            *getattr(self, "validation_comparisons", []),
        ]
        variants_tested = list(
            dict.fromkeys(item["variant"] for item in validation_comparisons)
        )

        report = {
            "input_shape": dataset_summary["tensor_shape"],
            "dataset_seed": dataset_summary["seed"],
            "class_sizes": dataset_summary["class_sizes"],
            "dataset_splits": dataset_summary["splits"],
            "model_configuration": {
                "variants_tested": variants_tested,
                "weights": _display_path(self.weights),
                "best_weights": _display_path(self.best_weights),
                "epochs": self.training_config["epochs"],
                "imgsz": self.imgsz,
                "batch": self.batch,
                "seed": self.seed,
                "device": predict_device,
            },
            "validation": {
                "history": self.validation_history,
                "comparisons": validation_comparisons,
                "best_epoch": best_epoch,
                "best_accuracy": validation_metrics["accuracy"] if best_epoch else None,
                "best_metrics": best_validation_metrics,
            },
            "final_test": {
                **test_metrics,
                "binary_healthy_vs_diseased": binary_metrics,
            },
            "artifacts": {
                "confusion_matrix_png": str(confusion_path),
                "binary_confusion_matrix_png": str(binary_matrix_path),
            },
        }
        json_path = output_path / "yolo_results.json"
        text_path = output_path / "yolo_results.txt"
        report["artifacts"]["json_report"] = str(json_path)
        report["artifacts"]["text_report"] = str(text_path)
        report["metrics_file"] = str(json_path)
        report["text_file"] = str(text_path)

        with json_path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
            file.write("\n")
        with text_path.open("w", encoding="utf-8") as file:
            file.write(format_results_report(report))
            file.write("\n")
        return report
