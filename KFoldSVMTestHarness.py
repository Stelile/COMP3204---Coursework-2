import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import KFoldSVM as svm

class TestKFoldSVM(unittest.TestCase):

    #setup for tests that make use of temporary files
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = self.root / "leaves"
        self.healthy = self.data / "Tomato_healthy"
        self.diseased = self.data / "Tomato_Early_blight"
        self.healthy.mkdir(parents=True)
        self.diseased.mkdir()
        location = patch.object(svm, "__file__", str(self.root / "KFoldSVM.py"))
        location.start()
        self.addCleanup(location.stop)

    #inspect any class labels, supported extensions, and ignored files
    def test_samples_load(self):
        #create hidden folder (should be ignored)
        hidden = self.data / ".hidden"
        hidden.mkdir()

        #hollow files with possible extensions and locations
        for path in [self.healthy / "a.JPG", 
                     self.diseased / "b.png", 
                     self.diseased / "c.jpeg", 
                     self.healthy / "notes.txt", 
                     hidden / "d.png"]:
            path.touch()

        #load image paths and class labels
        paths, labels = svm.load_samples(self.data)

        #only supported images should be loaded and labelled
        self.assertCountEqual([(p.name, y) for p, y in zip(paths, labels)], [("a.JPG", 0), ("b.png", 1), ("c.jpeg", 1)])
        self.assertEqual(len(paths), len(labels))

    #carry out preprocessing and feature extraction on two images
    def test_feature_matrix(self):
        paths = [self.healthy / "a.png", self.diseased / "b.png"]

        #constant green image for leaf representation
        test_image = np.zeros((32, 32, 3), dtype=np.uint8)
        test_image[:] = [0, 255, 0]
        Image.fromarray(test_image).save(paths[0])

        #leaf with brown patch
        test_image[10:22, 10:22] = [140, 60, 20]
        Image.fromarray(test_image).save(paths[1])

        #preprocess and feature extraction
        feature_matrix = svm.build_feature_matrix(paths, target_size=(32, 32))

        self.assertEqual(feature_matrix.shape, (2, 1452))
        self.assertTrue(np.isfinite(feature_matrix).all())
        self.assertFalse(np.array_equal(feature_matrix[0], feature_matrix[1]))

    #test what happens when the expected dataset is absent
    def test_absent_dataset(self):
        with self.assertRaises(FileNotFoundError):
            svm.run_train_val_test_pipeline(self.root / "missing")

    #test what happens when the given dataset is empty
    def test_empty_dataset(self):
        with self.assertRaisesRegex(ValueError, "No images"):
            svm.run_train_val_test_pipeline(self.data)

    #use phoney features and check to see if they get rejected
    def test_phoney_features(self):
        for value in [np.nan, np.inf]:
            with self.subTest(value=value):
                #return invalid values without needing an image
                with patch.object(svm, "preprocess_image"), patch.object(svm, "extract_feature", return_value=np.array([value])):
                    #look for ValueError
                    with self.assertRaisesRegex(ValueError, "NaN or infinite"):
                        svm.build_feature_matrix(["sample.png"])

    #record observed samples during scaling.
    def run_small_pipeline(self):
        groups = []

        #make 20 positive and 20 negative leaf samples
        test_labels = np.repeat([0, 1], 20)
        rng = np.random.default_rng(42)

        #initial column for unique id and random three features
        features = np.column_stack((np.arange(40), rng.normal(size=(40, 3))))

        #add class difference
        features[:, 1] += test_labels

        #used to extend the existing scaler and allows monitoring of used samples
        class RecordingScaler(svm.StandardScaler):

            def fit(self, X, y=None):
                #store sample ids
                self.training = set(X[:, 0])
                self.first_transform = True
                #fit as usual
                return super().fit(X, y)

            def transform(self, X, copy=None):
                #apply initial transform to training samples
                if self.first_transform:
                    self.first_transform = False
                else:
                    #store train and val test sample ids
                    groups.append((self.training, set(X[:, 0])))

                #scale as usual
                return super().transform(X, copy=copy)

        #replace dataset loading and feature extract with our fabricated data (track samples using moded scaler)
        with patch.object(svm, "load_samples", return_value=(list(range(40)), test_labels)), \
             patch.object(svm, "build_feature_matrix", return_value=features), \
             patch.object(svm, "StandardScaler", RecordingScaler), \
             patch.object(svm, "plot_split_distribution"), \
             patch.object(svm, "plot_tuning_results") as tuning, \
             patch.object(svm, "plot_val_vs_test") as results, \
             patch.object(svm, "plot_test_confusion_matrix") as predictions, \
             patch("builtins.print"):

            #run normal SVM train and eval pipeline
            svm.run_train_val_test_pipeline(self.data, random_state=42)

        return groups, tuning.call_args.args[0], results.call_args.args, predictions.call_args.args

    #each sample should be used for validation once per config
    def test_fold_sep(self):
        groupings, records, _, _ = self.run_small_pipeline()
        pool, test = groupings[-1]

        #hold 20% of samples back for later testing
        self.assertEqual(len(test), 8)

        self.assertTrue(pool.isdisjoint(test))

        #account for all 40 samples
        self.assertEqual(pool | test, set(range(40)))
        self.assertEqual(len(records), 4)
        self.assertEqual(len(groupings), 4 * 5 + 1)

        for initial in range(0, 20, 5):
            validated = []

            for train, val in groupings[initial:initial + 5]:
                #training and validation samples shouldn't overlap
                self.assertTrue(train.isdisjoint(val))
                #folds should use entire training or validation pool
                self.assertEqual(train | val, pool)

                #track samples used for validation
                validated.extend(val)

                for rows in (train, val):
                    self.assertEqual({int(i >= 20) for i in rows}, {0, 1})

            #all samples should have been used for validation once
            self.assertCountEqual(validated, pool)

if __name__ == "__main__":
    unittest.main(verbosity=2)