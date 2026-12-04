import unittest
import numpy as np

from leaf_background_removal import remove_leaf_background

class TestLeafBackgroundRemoval(unittest.TestCase):

    #test for removing background and ensuring that the foreground gets preserved
    def test_background_remove(self):
        test_image = np.full((64, 64, 3), 255, dtype=np.uint8)
        test_image[16:48, 16:48] = [0, 255, 0]

        result, mask = remove_leaf_background(test_image, return_mask=True)

        #inspect output formatting e.g. dimensions and type
        self.assertEqual(result.shape, test_image.shape)
        self.assertEqual(result.dtype, test_image.dtype)
        self.assertEqual(mask.shape, test_image.shape[:2])

        #mask should contain 0 and 255 exclusively
        np.testing.assert_array_equal(np.unique(mask), [0, 255])

        #only the green centre should remain
        np.testing.assert_array_equal(result[32, 32], [0, 255, 0])
        np.testing.assert_array_equal(result[0, 0], [0, 0, 0])

    #any isolated green leaf pixels should be removed
    def test_noise_remove(self):
        test_image = np.zeros((32, 32, 3), dtype=np.uint8)
        test_image[16, 16] = [0, 255, 0]

        result = remove_leaf_background(test_image, keep_largest_region=False)

        self.assertFalse(result.any())

    #test imitating a brown patch in a green leaf
    def test_leaf_brown_patch(self):
        test_image = np.zeros((64, 64, 3), dtype=np.uint8)
        test_image[8:56, 8:56] = [0, 255, 0]
        test_image[24:40, 24:40] = [20, 60, 140]

        result = remove_leaf_background(test_image)

        np.testing.assert_array_equal(result[24:40, 24:40], test_image[24:40, 24:40])

    #calls with a missing image or grayscale image should get rejected
    def test_invalid(self):
        with self.assertRaises(ValueError):
            remove_leaf_background(None)
        with self.assertRaises(ValueError):
            remove_leaf_background(np.zeros((32, 32), dtype=np.uint8))

if __name__ == "__main__":
    unittest.main(verbosity=2)