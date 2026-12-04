import unittest
import numpy as np

from Gaussian import reduce_noise

class Test_Gaussian(unittest.TestCase):

    #variation in noisier images should get reduced by smoothing
    def test_noise_reduction(self):
        rng = np.random.default_rng(42)
        test_image = rng.normal(100, 20, (32, 32))

        result = reduce_noise(test_image)

        self.assertLess(result.std(), test_image.std())

    #when we use a negative sigma and error should be raised
    def test_negative_sigma(self):
        with self.assertRaises(ValueError):
            reduce_noise(np.zeros((5, 5)), sigma=-1)

    #when we use a sigma of zero the image should remain unchanged but should be stored separately
    def test_zero_sigma(self):
        test_image = np.arange(25, dtype=np.uint8).reshape(5, 5)
        test_result = reduce_noise(test_image, sigma=0)

        np.testing.assert_array_equal(test_result, test_image)

        self.assertFalse(np.shares_memory(test_result, test_image))

    #when we use a constant image it should remain constant
    def test_constant_image(self):
        test_image = np.full((7, 9), 100, dtype=np.uint8)
        test_colour = np.empty((7, 9, 3), dtype=np.uint8)
        test_colour[:] = [30, 100, 200]

        for image in (test_image, test_colour):
            with self.subTest(shape=image.shape):
                test_result = reduce_noise(image)

                self.assertEqual(test_result.shape, image.shape)
                self.assertEqual(test_result.dtype, image.dtype)
            
                np.testing.assert_array_equal(test_result, image)

    #checks that brighter pixels get spread correctly over neighbour pixels
    def test_image_brightness_smoothing(self):
        test_image = np.zeros((9, 9))
        test_image[4, 4] = 1

        result = reduce_noise(test_image)

        #is the centre less bright
        self.assertLess(result[4, 4], 1)
        #does brightness decrease with further away pixels
        self.assertGreater(result[4, 4], result[4, 5])
        self.assertGreater(result[4, 5], result[4, 6])
        self.assertGreater(result[4, 6], 0)
        #does the total brightness remain the same
        self.assertAlmostEqual(result.sum(), 1)

        #is the smoothing symmetrical
        np.testing.assert_allclose(result, np.rot90(result))

if __name__ == "__main__":
    unittest.main(verbosity=2)