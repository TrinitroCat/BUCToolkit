"""Regression tests for the explicit ImageDataLoader."""

import unittest

import torch as th

from BUCToolkit.api.DataLoaders import ImageData, ImageDataLoader


def make_image_data(n_images=2, n_atom=3):
    pos = th.zeros((n_images, n_atom, 3))
    atomic_numbers = th.ones((n_images, n_atom), dtype=th.long)
    cell = th.eye(3).expand(n_images, 3, 3).clone()
    return ImageData(pos=pos, atomic_numbers=atomic_numbers, cell=cell)


class ImageDataLoaderTest(unittest.TestCase):
    def test_iterates_image_sets(self):
        """The loader yields one ImageData per dataset item and resets on iter."""
        loader = ImageDataLoader(
            {'data': [make_image_data(2, 3), make_image_data(3, 2)]},
            batch_size=1,
            device='cpu',
        )
        self.assertEqual(loader._LOADER_TYPE, 'IMAGES')
        self.assertEqual(len(loader), 2)
        items = list(loader)
        self.assertEqual(len(items), 2)
        self.assertIsInstance(items[0], ImageData)
        self.assertIsInstance(items[1], ImageData)
        self.assertEqual(items[0].n_images, 2)
        self.assertEqual(items[1].n_images, 3)
        self.assertEqual(len(list(loader)), 2)

    def test_device_conversion(self):
        """Yields tensors on the requested device."""
        loader = ImageDataLoader(
            {'data': [make_image_data()]}, batch_size=1, device='cpu'
        )
        item = next(iter(loader))
        self.assertEqual(item.pos.device.type, 'cpu')

    def test_invalid_inputs_raise(self):
        """Non-mapping, missing data, non-ImageData, and batch size errors."""
        with self.assertRaises(TypeError):
            ImageDataLoader([make_image_data()], 1, 'cpu')
        with self.assertRaises(ValueError):
            ImageDataLoader({'items': [make_image_data()]}, 1, 'cpu')
        with self.assertRaises(TypeError):
            ImageDataLoader({'data': make_image_data()}, 1, 'cpu')
        with self.assertRaises(ValueError):
            ImageDataLoader({'data': []}, 1, 'cpu')
        with self.assertRaises(TypeError):
            ImageDataLoader({'data': [object()]}, 1, 'cpu')
        with self.assertRaises(ValueError):
            ImageDataLoader({'data': [make_image_data()]}, 2, 'cpu')


if __name__ == '__main__':
    unittest.main()
