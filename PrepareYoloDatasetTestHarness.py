"""Unit tests for deterministic PlantVillage split preparation."""

import csv
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from PrepareYoloDataset import (
    load_split_manifest,
    prepare_dataset,
    summarize_prepared_dataset,
)


class TestYoloDatasetSplits(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.source = self.root / "PlantVillage"
        class_folders = (
            "Tomato___Early_blight",
            "Tomato___Tomato_healthy",
            "Tomato___Septoria_leaf_spot",
        )
        for class_index, class_folder in enumerate(class_folders):
            folder = self.source / class_folder
            folder.mkdir(parents=True)
            for image_index in range(8):
                image = Image.new(
                    "RGB",
                    (40 + image_index, 32),
                    (class_index * 60, image_index * 10, 100),
                )
                image.save(folder / "leaf_{}.jpg".format(image_index))

    def tearDown(self):
        self.temporary_directory.cleanup()

    @staticmethod
    def _assignments(manifest_path):
        assignments, seed = load_split_manifest(str(manifest_path))
        return assignments, seed

    def test_seeded_splits_are_repeatable_and_cover_every_class(self):
        first = prepare_dataset(
            str(self.source), str(self.root / "first"), seed=37, image_size=224
        )
        second = prepare_dataset(
            str(self.source), str(self.root / "second"), seed=37, image_size=224
        )

        first_assignments, first_seed = self._assignments(first / "split_manifest.csv")
        second_assignments, second_seed = self._assignments(second / "split_manifest.csv")
        self.assertEqual(first_seed, 37)
        self.assertEqual(second_seed, 37)
        self.assertEqual(first_assignments, second_assignments)
        for class_name in ("Blight", "Healthy", "Septoria"):
            class_splits = {
                split
                for label, split in first_assignments.values()
                if label == class_name
            }
            self.assertEqual(class_splits, {"train", "val", "test"})
            for split in ("train", "val", "test"):
                self.assertTrue((first / split / class_name).is_dir())

    def test_manifest_replay_preserves_assignments_and_seed(self):
        original = prepare_dataset(
            str(self.source), str(self.root / "original"), seed=11
        )
        replayed = prepare_dataset(
            str(self.source),
            str(self.root / "replayed"),
            seed=11,
            split_manifest=str(original / "split_manifest.csv"),
        )
        original_assignments, _ = self._assignments(original / "split_manifest.csv")
        replayed_assignments, replayed_seed = self._assignments(replayed / "split_manifest.csv")
        self.assertEqual(original_assignments, replayed_assignments)
        self.assertEqual(replayed_seed, 11)

        with self.assertRaisesRegex(ValueError, "Use the same seed"):
            prepare_dataset(
                str(self.source),
                str(self.root / "wrong-seed"),
                seed=12,
                split_manifest=str(original / "split_manifest.csv"),
            )

    def test_manifest_has_unique_complete_source_assignments(self):
        output = prepare_dataset(str(self.source), str(self.root / "dataset"), seed=5)
        with (output / "split_manifest.csv").open(
            "r", newline="", encoding="utf-8"
        ) as file:
            rows = list(csv.DictReader(file))
        sources = [row["source"] for row in rows]
        self.assertEqual(len(sources), len(set(sources)))
        self.assertEqual(len(rows), 24)
        self.assertTrue(all(row["seed"] == "5" for row in rows))
        for row in rows:
            output_path = output / row["output"]
            self.assertTrue(output_path.is_file())
            self.assertEqual(output_path.parts[-3:-1], (row["split"], row["class"]))

        manifest_test_files = {
            output / row["output"] for row in rows if row["split"] == "test"
        }
        actual_test_files = set((output / "test").glob("*/*.jpg"))
        self.assertEqual(manifest_test_files, actual_test_files)

    def test_summary_reports_exact_counts_shape_and_split_percentages(self):
        output = prepare_dataset(
            str(self.source), str(self.root / "summary-data"), seed=23, image_size=32
        )

        summary = summarize_prepared_dataset(str(output), image_size=32)

        self.assertEqual(summary["total_images"], 24)
        self.assertEqual(summary["tensor_shape"], [24, 32, 32, 3])
        self.assertEqual(
            summary["class_sizes"],
            {"Healthy": 8, "Blight": 8, "Septoria": 8},
        )
        self.assertEqual(summary["seed"], 23)
        self.assertEqual(
            {name: split["count"] for name, split in summary["splits"].items()},
            {"train": 18, "val": 3, "test": 3},
        )
        self.assertAlmostEqual(summary["splits"]["train"]["percentage"], 75.0)
        self.assertAlmostEqual(summary["splits"]["val"]["percentage"], 12.5)
        self.assertAlmostEqual(summary["splits"]["test"]["percentage"], 12.5)

    def test_summary_rejects_identical_image_content_across_splits(self):
        output = prepare_dataset(
            str(self.source), str(self.root / "overlap-data"), seed=24, image_size=32
        )
        train_image = next((output / "train" / "Blight").glob("*.jpg"))
        test_image = next((output / "test" / "Blight").glob("*.jpg"))
        test_image.write_bytes(train_image.read_bytes())

        with self.assertRaisesRegex(
            ValueError, "Duplicate prepared image content found in train and test"
        ):
            summarize_prepared_dataset(str(output), image_size=32)

    def test_non_tomato_blight_images_are_excluded(self):
        potato_dir = self.source / "Potato___Early_blight"
        potato_dir.mkdir()
        Image.new("RGB", (32, 32), (200, 30, 30)).save(potato_dir / "potato.jpg")

        output = prepare_dataset(
            str(self.source), str(self.root / "tomato-only"), seed=29
        )
        assignments, _ = self._assignments(output / "split_manifest.csv")

        self.assertEqual(len(assignments), 24)
        self.assertTrue(all(not source.startswith("Potato") for source in assignments))

    def test_identical_image_content_in_different_classes_is_rejected(self):
        original = self.source / "Tomato___Early_blight" / "leaf_0.jpg"
        conflicting = self.source / "Tomato___Tomato_healthy" / "same_image.jpg"
        shutil.copy2(str(original), str(conflicting))

        with self.assertRaisesRegex(ValueError, "assigned to multiple classes"):
            prepare_dataset(
                str(self.source), str(self.root / "conflicting-classes"), seed=30
            )

    def test_zip_and_extracted_sources_produce_identical_assignments(self):
        early_blight = self.source / "Tomato___Early_blight"
        shutil.copy2(
            str(early_blight / "leaf_0.jpg"),
            str(early_blight / "duplicate_content_different_name.jpg"),
        )
        nested_dataset = self.source / "PlantVillage"
        for class_dir in tuple(path for path in self.source.iterdir() if path.is_dir()):
            if class_dir == nested_dataset:
                continue
            nested_class_dir = nested_dataset / class_dir.name
            nested_class_dir.mkdir(parents=True)
            for image_path in class_dir.glob("*.jpg"):
                shutil.copy2(str(image_path), str(nested_class_dir / image_path.name))

        archive_path = self.root / "PlantVillage.zip"
        with zipfile.ZipFile(str(archive_path), "w") as archive:
            for image_path in self.source.rglob("*.jpg"):
                member_path = image_path.relative_to(self.source).as_posix()
                archive.write(str(image_path), "PlantVillage/" + member_path)

        extracted_output = prepare_dataset(
            str(self.source), str(self.root / "from-directory"), seed=19
        )
        archive_output = prepare_dataset(
            str(archive_path), str(self.root / "from-archive"), seed=19
        )
        extracted_assignments, _ = self._assignments(
            extracted_output / "split_manifest.csv"
        )
        archive_assignments, _ = self._assignments(
            archive_output / "split_manifest.csv"
        )
        self.assertEqual(extracted_assignments, archive_assignments)
        self.assertEqual(len(extracted_assignments), 24)
        with (archive_output / "split_manifest.csv").open(
            "r", newline="", encoding="utf-8"
        ) as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(
            {
                archive_output / row["output"] for row in rows if row["split"] == "test"
            },
            set((archive_output / "test").glob("*/*.jpg")),
        )

    def test_conflicting_duplicate_zip_members_are_rejected(self):
        archive_path = self.root / "conflicting-duplicates.zip"
        original = self.source / "Tomato___Early_blight" / "leaf_0.jpg"
        different = self.source / "Tomato___Early_blight" / "leaf_1.jpg"
        with zipfile.ZipFile(str(archive_path), "w") as archive:
            archive.write(
                str(original),
                "PlantVillage/Tomato___Early_blight/leaf_0.jpg",
            )
            archive.write(
                str(different),
                "PlantVillage/PlantVillage/Tomato___Early_blight/leaf_0.jpg",
            )

        with self.assertRaisesRegex(ValueError, "different archive members"):
            prepare_dataset(
                str(archive_path), str(self.root / "conflicting-output"), seed=31
            )

    def test_invalid_fractions_and_existing_output_are_rejected(self):
        output = prepare_dataset(
            str(self.source), str(self.root / "protected-output"), seed=7
        )
        with self.assertRaises(FileExistsError):
            prepare_dataset(str(self.source), str(output), seed=7)
        with self.assertRaisesRegex(ValueError, "sum to less than 1"):
            prepare_dataset(
                str(self.source),
                str(self.root / "invalid-fractions"),
                val_fraction=0.6,
                test_fraction=0.4,
            )
        prepare_dataset(str(self.source), str(output), seed=7, overwrite=True)

    def test_missing_tomato_class_is_reported(self):
        incomplete_source = self.root / "incomplete"
        for class_index, class_folder in enumerate(
            ("Tomato___Early_blight", "Tomato___Tomato_healthy")
        ):
            folder = incomplete_source / class_folder
            folder.mkdir(parents=True)
            Image.new(
                "RGB", (32, 32), (class_index * 60 + 20, 40, 60)
            ).save(folder / "leaf.jpg")

        with self.assertRaisesRegex(ValueError, "missing tomato classes: Septoria"):
            prepare_dataset(str(incomplete_source), str(self.root / "incomplete-out"))

    def test_corrupt_image_fails_with_source_context_and_cleans_staging(self):
        corrupt_image = self.source / "Tomato___Early_blight" / "bad.jpg"
        corrupt_image.write_bytes(b"not an image")
        output = self.root / "corrupt-image-out"

        with self.assertRaisesRegex(
            ValueError, "Could not read image 'Tomato___Early_blight/bad.jpg'"
        ):
            prepare_dataset(str(self.source), str(output), seed=3)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob("corrupt-image-out.tmp-*")), [])

    def test_invalid_zip_archive_is_reported(self):
        archive_path = self.root / "broken.zip"
        archive_path.write_text("not a ZIP file", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "not a readable ZIP archive"):
            prepare_dataset(str(archive_path), str(self.root / "broken-zip-out"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
