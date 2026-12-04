import unittest
import numpy as np
import tempfile

from pathlib import Path
from PIL import Image
from ImagePreprocessing import preprocess_image


class TestImagePreprocessing(unittest.TestCase):

    #used to make a temp folder for setup
    def setUp(self):
        self.temp_folder = tempfile.TemporaryDirectory()
        self.image_path = Path(self.temp_folder.name) / "test_image.png"

    #used after test to remove the temp folder setup
    def tearDown(self):
        self.temp_folder.cleanup()

    #checks the type, size, and range of outputs
    def test_output_formatting(self):
        test_image = np.zeros((64, 64, 3), dtype=np.uint8)
        test_image[:, :, 1] = 255

        Image.fromarray(test_image).save(self.image_path)
        result = preprocess_image(str(self.image_path), target_size=(40, 32))

        self.assertEqual(result.shape, (32, 40, 3))

        self.assertTrue(np.issubdtype(result.dtype, np.floating))
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.all(result <= 1))

    #checks the conversion of an entirely green RGB image to HSV
    def test_hsv_conversion(self):
        test_image = np.zeros((32, 32, 3), dtype=np.uint8)
        test_image[:, :] = [0, 255, 0]

        Image.fromarray(test_image).save(self.image_path)
        result = preprocess_image(str(self.image_path), target_size=(32, 32))

        expected_hsv_image = [1 / 3, 1.0, 1.0]

        np.testing.assert_allclose(result[16, 16], expected_hsv_image, atol=1e-5)

    #checks that background gets removed correctly and that the foreground gets preserved
    def test_background_remove(self):
        test_image = np.full((64, 64, 3), 255, dtype=np.uint8)
        test_image[16:48, 16:48] = [0, 255, 0]

        Image.fromarray(test_image).save(self.image_path)

        result = preprocess_image(str(self.image_path), target_size=(64, 64))

        #green image centre should stay
        #corner should go
        np.testing.assert_allclose(result[32, 32], [1 / 3, 1, 1], atol=1e-5)
        np.testing.assert_allclose(result[0, 0], [0, 0, 0], atol=1e-5)

    #checks if alpha channel images get handled as they should
    def test_alpha_channel_handelling(self):
        test_image = np.zeros((32, 32, 4), dtype=np.uint8)
        test_image[:, :] = [0, 255, 0, 255]

        Image.fromarray(test_image).save(self.image_path)

        result = preprocess_image(str(self.image_path), target_size=(32, 32))

        self.assertEqual(result.shape, (32, 32, 3))

        np.testing.assert_allclose(result[16, 16], [1 / 3, 1, 1], atol=1e-5)

    #checks how missing images get handled
    def test_invalid_image_path(self):
        with self.assertRaises(FileNotFoundError):
            preprocess_image(str(self.image_path))

if __name__ == "__main__":
    unittest.main(verbosity=2)