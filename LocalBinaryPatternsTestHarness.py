import unittest
import numpy as np

from LocalBinaryPatterns import extract_lbp

class TestLBP(unittest.TestCase):

    #when we use this test image our expected code should be 139
    def test_known_pattern(self):
        test_image = np.array([[6, 5, 4], [7, 5, 6], [4, 4, 4]], dtype=np.uint8)
        test_patterns, test_histogram = extract_lbp(test_image)

        np.testing.assert_array_equal(test_patterns, [[139]])

        expected_histogram = np.zeros(256)
        expected_histogram[139] = 1.0

        np.testing.assert_array_equal(test_histogram, expected_histogram)

    #masks that dont match the given image should be rejected
    def test_invalid_mask_size(self):
        test_image = np.zeros((5, 5))
        mask = np.ones((4, 5))

        with self.assertRaises(ValueError):
            extract_lbp(test_image, mask=mask)

    #LBP codes should be represented correctly
    def test_lbp_proportions(self):
        test_image = np.zeros((3, 5), dtype=np.uint8)
        test_image[1, 2] = 255

        test_patterns, test_histogram = extract_lbp(test_image)

        np.testing.assert_array_equal(test_patterns, [[255, 0, 255]])

        #2/3 patterns should be 255
        #1/3 patterns should be 0
        expected = np.zeros(256)
        expected[0] = 1 / 3
        expected[255] = 2 / 3

        np.testing.assert_allclose(test_histogram, expected)

    def test_mask_neighbourhood_selection(self):
        test_image = np.zeros((7, 7), dtype=np.uint8)
        test_image[2:5, 2:5] = [[6, 5, 4], [7, 5, 6], [4, 4, 4]]

        test_mask = np.zeros((7, 7), dtype=np.uint8)
        test_mask[2:5, 2:5] = 255

        _, test_histogram = extract_lbp(test_image, mask=test_mask)

        expected_histogram = np.zeros(256)
        expected_histogram[139] = 1.0

        np.testing.assert_array_equal(test_histogram, expected_histogram)

    #small or colour images get rejected
    def test_image_validity(self):
        for shape in [(2, 5), (5, 2), (5, 5, 3)]:
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    extract_lbp(np.zeros(shape))

    #constant images should produce codes of 255
    def test_constant_image(self):
        test_image = np.full((7, 9), 100, dtype=np.uint8)
        test_patterns, test_histogram = extract_lbp(test_image)

        self.assertEqual(test_patterns.shape, (5, 7))
        self.assertTrue(np.all(test_patterns == 255))
        self.assertEqual(test_histogram[255], 1.0)

if __name__ == "__main__":
    unittest.main(verbosity=2)