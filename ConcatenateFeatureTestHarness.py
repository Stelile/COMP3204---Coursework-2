import unittest
import cv2
import numpy as np

from ConcatenateFeature import extract_feature
from LocalBinaryPatterns import extract_lbp
from glcm import glcm_features
from ColorHistogram import extract_color_features


class TestConcatenateFeature(unittest.TestCase):

    def test_size_format(self):
        test_image = np.full((32, 32), 0.5, dtype=np.float32)
        test_features = extract_feature(test_image)

        #there should be 256 LBP, 6 GLCM, and 1190 Colour features for a total of 1452
        self.assertEqual(test_features.shape, (1452,))
        self.assertTrue(np.issubdtype(test_features.dtype, np.number))
        self.assertTrue(np.isfinite(test_features).all())

    #output of feature extraction should be in the expected order
    def test_feature_vector_order(self):
        test_image = np.tile(np.arange(32, dtype=np.uint8) * 8, (32, 1))

        #the image need to be normalised for combined feature extract
        normalised_test_image = test_image.astype(np.float32) / 255.0

        #all image pixels should be included
        test_mask = np.full((32, 32), 255, dtype=np.uint8)

        bgr_image = cv2.cvtColor(test_image, cv2.COLOR_GRAY2BGR)

        _, expected_lbp = extract_lbp(test_image, mask=test_mask)
        expected_glcm = glcm_features(test_image, mask=test_mask)
        expected_colour = extract_color_features(bgr_image, mask=test_mask)["feature_vector"]
        expected_features = np.concatenate([expected_lbp, expected_glcm, expected_colour])

        actual_features = extract_feature(normalised_test_image, mask=test_mask)

        np.testing.assert_allclose(actual_features, expected_features)

    #look for correct mask usage by feature extraction
    def test_mask_handling(self):
        test_image = np.full((32, 32), 200, dtype=np.uint8)
        test_image[8:24, 8:24] = 100

        normalised_test_image = test_image.astype(np.float32) / 255.0

        #should only use the central section of the image
        test_mask = np.zeros((32, 32), dtype=np.uint8)
        test_mask[8:24, 8:24] = 255

        bgr_image = cv2.cvtColor(test_image, cv2.COLOR_GRAY2BGR)
        features = extract_feature(normalised_test_image, mask=test_mask)

        _, expected_lbp = extract_lbp(test_image, mask=test_mask)
        expected_glcm = glcm_features(test_image, mask=test_mask)
        expected_colour = extract_color_features(bgr_image, mask=test_mask)["feature_vector"]

        np.testing.assert_allclose(features[:256], expected_lbp)
        np.testing.assert_allclose(features[256:262], expected_glcm)
        np.testing.assert_allclose(features[262:], expected_colour)

    #checks the handling of a normalised HSV test image
    def test_hsv(self):
        test_image = np.zeros((32, 32, 3), dtype=np.float32)
        #the test image should be entirely green
        test_image[:, :, 0] = 1 / 3
        test_image[:, :, 1] = 1.0
        test_image[:, :, 2] = 1.0

        bgr_image = np.zeros((32, 32, 3), dtype=np.uint8)
        bgr_image[:, :, 1] = 255

        features = extract_feature(test_image)
        expected_colour = extract_color_features(bgr_image)["feature_vector"]

        self.assertEqual(features.shape, (1452,))
        self.assertTrue(np.isfinite(features).all())
        np.testing.assert_allclose(features[262:], expected_colour)


if __name__ == "__main__":
    unittest.main(verbosity=2)