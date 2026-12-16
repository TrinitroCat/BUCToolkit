"""Focused analytic tests for trajectory postprocessing calculators."""

import math
import tempfile
import unittest

import numpy as np
import torch as th

from BUCToolkit.BatchStructures import ArrayDumper
from BUCToolkit.Postprocessing import (
    BlueMoonCalculator,
    ConstraintWorkCalculator,
    MDTrajectory,
    VibrationalSpectrumCalculator,
)


KB_EV_PER_K = 8.617333262145e-5


def _write_named_md_segment(dumper, atomic_numbers, columns):
    """Append one regular-batch named trajectory segment to a dumper."""
    atomic_numbers = np.asarray(atomic_numbers, dtype=np.int64)
    if atomic_numbers.ndim == 1:
        atomic_numbers = atomic_numbers[None, :]
    n_batch, n_atom = atomic_numbers.shape
    n_frame = len(next(iter(columns.values())))
    if any(len(values) != n_frame for values in columns.values()):
        raise ValueError('All synthetic dump columns must have the same frame count.')

    cell = np.zeros((n_batch, 3, 3), dtype=np.float32)
    fixed_mask = np.ones((n_batch, n_atom, 3), dtype=np.float32)
    dumper.start_from_arrays(
        1, cell, atomic_numbers, fixed_mask,
        names=('cell_vec', 'atomic_numbers', 'fixed_mask'),
    )
    dumper.step(cell, atomic_numbers, fixed_mask)

    names = tuple(columns)
    prototypes = tuple(np.asarray(columns[name][0]) for name in names)
    dumper.start_from_arrays(n_frame, *prototypes, names=names)
    for frame in range(n_frame):
        dumper.step(*(np.asarray(columns[name][frame]) for name in names))


def _write_named_md_dump(path, atomic_numbers, **columns):
    """Write one regular-batch named trajectory for calculator tests."""
    dumper = ArrayDumper(path, mode='x')
    _write_named_md_segment(dumper, atomic_numbers, columns)
    dumper.close()


def _write_named_md_dump_segments(path, segments):
    """Write independent regular-batch trajectory segments into one file."""
    dumper = ArrayDumper(path, mode='x')
    for atomic_numbers, columns in segments:
        _write_named_md_segment(dumper, atomic_numbers, columns)
    dumper.close()


class PostprocessingTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tempdir.cleanup()

    def _path(self, name):
        return f'{self.tempdir.name}/{name}'

    def test_vibrational_spectrum_recovers_known_modes(self):
        """FFT(VACF) peaks at the two imposed harmonic frequencies."""
        n_frame = 128
        time = np.arange(n_frame, dtype=np.float64)
        frequencies = (8. / n_frame, 16. / n_frame)
        velocities = np.zeros((n_frame, 2, 2, 3), dtype=np.float32)
        for image, frequency in enumerate(frequencies):
            signal = np.cos(2. * np.pi * frequency * time)
            velocities[:, image, 0, image] = signal
            velocities[:, image, 1, image] = -signal

        path = self._path('spectrum.bin')
        _write_named_md_dump(
            path,
            atomic_numbers=np.ones((2, 2), dtype=np.int64),
            V=velocities,
        )
        calculator = VibrationalSpectrumCalculator(path, sample_spacing_fs=1.)
        results = calculator.calculate(
            window=None,
            n_fft=256,
            max_lag=n_frame,
            detrend=True,
        )
        self.assertEqual(len(results), 1)
        result = results[0]

        for image, expected_frequency in enumerate(frequencies):
            peak_index = 1 + np.argmax(result.spectrum[image, 1:])
            self.assertAlmostEqual(
                result.frequency_fs_inv[peak_index],
                expected_frequency,
                delta=result.frequency_fs_inv[1] - result.frequency_fs_inv[0],
            )
        self.assertTrue(np.allclose(result.vacf[:, 0], 1., atol=1e-12))

    def test_trajectory_loader_preserves_irregular_images(self):
        """Atom-wise irregular columns remain separated per real structure."""
        path = self._path('irregular.bin')
        batch_indices = np.asarray((1, 2), dtype=np.int64)
        cell = np.zeros((2, 3, 3), dtype=np.float32)
        atomic_numbers = np.asarray((1, 8, 1), dtype=np.int64)
        fixed_mask = np.ones((1, 3, 3), dtype=np.float32)
        velocity = np.arange(9, dtype=np.float32).reshape(1, 3, 3)
        force = np.asarray(((1.,), (2.,)), dtype=np.float32)

        dumper = ArrayDumper(path, mode='x')
        dumper.start_from_arrays(
            1, batch_indices, cell, atomic_numbers, fixed_mask,
            names=('batch_indices', 'cell_vec', 'atomic_numbers', 'fixed_mask'),
        )
        dumper.step(batch_indices, cell, atomic_numbers, fixed_mask)
        dumper.start_from_arrays(2, velocity, force, names=('V', 'Fc'))
        dumper.step(velocity, force)
        dumper.step(velocity + 10., force + 10.)
        dumper.close()

        trajectory = MDTrajectory(path)
        velocities = trajectory.by_image('V')
        self.assertEqual(trajectory.n_images, 2)
        self.assertEqual(trajectory.n_frames, 2)
        self.assertEqual(velocities[0].shape, (2, 1, 3))
        self.assertEqual(velocities[1].shape, (2, 2, 3))
        self.assertTrue(np.array_equal(trajectory.atomic_numbers[1], (8, 1)))

    def test_trajectory_loader_reads_independent_segments(self):
        """Appended batches keep their own headers and image layouts."""
        path = self._path('multi_segment.bin')
        _write_named_md_dump_segments(path, [
            (
                np.asarray(((1,),), dtype=np.int64),
                {'V': np.arange(9, dtype=np.float32).reshape(3, 1, 1, 3) + 1.},
            ),
            (
                np.asarray(((1, 1), (8, 1)), dtype=np.int64),
                {'V': np.arange(24, dtype=np.float32).reshape(2, 2, 2, 3) + 1.},
            ),
        ])
        trajectory = MDTrajectory(path)
        self.assertEqual(len(trajectory), 2)
        self.assertEqual(len(trajectory.segments), 2)
        first, second = trajectory.segments
        self.assertEqual(first['n_frames'], 3)
        self.assertEqual(first['n_images'], 1)
        self.assertEqual(second['n_frames'], 2)
        self.assertEqual(second['n_images'], 2)
        self.assertEqual(first['atomic_numbers'][0].tolist(), [1])
        self.assertEqual(second['atomic_numbers'][1].tolist(), [8, 1])
        self.assertTrue(np.allclose(second['masses'][1], [15.999, 1.008]))
        self.assertEqual(trajectory.n_images, (1, 2))
        self.assertEqual(trajectory.n_frames, (3, 2))
        self.assertEqual(
            [value.shape for value in trajectory.by_image('V')[0]],
            [(3, 1, 3)],
        )
        self.assertEqual(
            [value.shape for value in trajectory.by_image('V')[1]],
            [(2, 2, 3), (2, 2, 3)],
        )

    def test_calculators_return_one_result_per_segment(self):
        """Each independent segment is calculated and returned in file order."""
        path = self._path('multi_segment_calc.bin')
        segments = []
        for n_frame, n_images, force, atomic_numbers, cv_targets, image_weights in (
                (
                    6, 2, 1.,
                    np.asarray(((1,), (1,)), dtype=np.int64),
                    np.asarray((0., 1.), dtype=np.float64),
                    np.asarray((0.5, 0.5), dtype=np.float64),
                ),
                (
                    5, 3, 2.,
                    np.asarray(((1,), (8,), (1,)), dtype=np.int64),
                    np.asarray((0., 1., 2.), dtype=np.float64),
                    np.asarray((0.5, 1., 0.5), dtype=np.float64),
                ),
        ):
            target = np.linspace(0., 1., n_frame, dtype=np.float32)
            coordinates = np.zeros(
                (n_frame, n_images, 1, 3), dtype=np.float32
            )
            coordinates[:, :, 0, 0] = target[:, None]
            forces = np.zeros((n_frame, n_images, 1), dtype=np.float32)
            forces[:, :, 0] = force
            segments.append((
                atomic_numbers,
                {
                    'X': coordinates,
                    'V': np.ones_like(coordinates),
                    'Fc': forces,
                    'CV': np.broadcast_to(
                        cv_targets[None, :], (n_frame, n_images)
                    ).copy(),
                    'integral_weights': np.broadcast_to(
                        image_weights[None, :], (n_frame, n_images)
                    ).copy(),
                },
            ))
        _write_named_md_dump_segments(path, segments)

        work_results = ConstraintWorkCalculator(path).calculate(
            cv_func=lambda X: X[0, 0].reshape(1),
            temperature=300.,
        )
        self.assertEqual(len(work_results), 2)
        self.assertEqual(
            [result.work.shape for result in work_results],
            [(2,), (3,)],
        )
        self.assertEqual(
            [result.cumulative_work.shape for result in work_results],
            [(6, 2), (5, 3)],
        )
        self.assertTrue(np.allclose(work_results[0].work, [1., 1.]))
        self.assertTrue(np.allclose(work_results[1].work, [2., 2., 2.]))

        blue_results = BlueMoonCalculator(path).calculate(
            cv_column='CV',
            use_fixman=False,
        )
        self.assertEqual(len(blue_results), 2)
        self.assertEqual(
            [result.mean_force.shape for result in blue_results],
            [(2, 1), (3, 1)],
        )
        for result, expected in zip(
                blue_results,
                (np.asarray((0., 1.)), np.asarray((0., 2., 4.))),
        ):
            fep_values = result.make_fep()(
                result.collective_variable_path[:, 0]
            )
            self.assertTrue(np.allclose(fep_values, expected))
            grid, values = result.free_energy()
            self.assertEqual(grid.shape, (50,))
            self.assertEqual(values.shape, (50,))

        vib_results = VibrationalSpectrumCalculator(
            path, sample_spacing_fs=1.
        ).calculate(remove_center_of_mass=False)
        self.assertEqual(len(vib_results), 2)
        self.assertEqual(
            [result.vacf.shape for result in vib_results],
            [(2, 6), (3, 5)],
        )

    def test_constraint_work_and_jarzynski_average(self):
        """Right-staged multipliers reproduce analytic work trajectories."""
        n_frame = 5
        n_batch = 3
        target = np.linspace(0., 1., n_frame, dtype=np.float32)
        coordinates = np.zeros((n_frame, n_batch, 1, 3), dtype=np.float32)
        coordinates[:, :, 0, 0] = target[:, None]
        forces = np.zeros((n_frame, n_batch, 1), dtype=np.float32)
        forces[1:, :, 0] = np.asarray((1., 2., 3.), dtype=np.float32)

        path = self._path('work.bin')
        _write_named_md_dump(
            path,
            atomic_numbers=np.ones((n_batch, 1), dtype=np.int64),
            X=coordinates,
            Fc=forces,
        )
        temperature = 300.
        results = ConstraintWorkCalculator(path).calculate(
            cv_func=lambda X: X[0, 0].reshape(1),
            temperature=temperature,
        )
        self.assertEqual(len(results), 1)
        result = results[0]

        expected_work = np.asarray((1., 2., 3.))
        beta = 1. / (KB_EV_PER_K * temperature)
        expected_delta_f = -math.log(np.mean(np.exp(-beta * expected_work))) / beta
        self.assertTrue(np.allclose(result.work, expected_work, atol=1e-7))
        self.assertTrue(np.allclose(result.cumulative_work[-1], expected_work))
        self.assertAlmostEqual(result.jarzynski_free_energy, expected_delta_f, places=12)

    def test_blue_moon_reads_stored_weights(self):
        """Stored final weights combine the Fixman-corrected image forces."""
        n_frame = 20
        n_batch = 3
        temperature = 300.
        cv_targets = np.asarray(((0.,), (1.,), (2.,)), dtype=np.float64)
        constraint_forces = np.broadcast_to(
            np.asarray((0., 2., 4.), dtype=np.float32)[None, :, None],
            (n_frame, n_batch, 1),
        ).copy()
        geometric_force = np.full((n_frame, n_batch, 1), 0.5, dtype=np.float32)
        weights = np.broadcast_to(
            np.asarray((1., 2., 4.), dtype=np.float32)[None, :],
            (n_frame, n_batch),
        ).copy()
        image_weights = np.broadcast_to(
            np.asarray((0.5, 1., 0.5), dtype=np.float64)[None, :],
            (n_frame, n_batch),
        ).copy()

        path = self._path('blue_moon.bin')
        _write_named_md_dump(
            path,
            atomic_numbers=np.ones((n_batch, 1), dtype=np.int64),
            Fc=constraint_forces,
            G=geometric_force,
            w=weights,
            integral_weights=image_weights,
        )
        trajectory = MDTrajectory(path)
        results = BlueMoonCalculator(trajectory).calculate(
            cv_values=cv_targets,
            temperature=temperature,
            block_size=5,
        )
        self.assertEqual(len(results), 1)
        result = results[0]

        correction = KB_EV_PER_K * temperature * 0.5
        expected_force = np.asarray((0., 2., 4.)) + correction
        expected_free_energy = np.asarray((
            0.,
            1. + correction,
            4. + 2. * correction,
        ))
        self.assertTrue(np.allclose(result.mean_force[:, 0], expected_force))
        fep_values = result.make_fep()(
            result.collective_variable_path[:, 0]
        )
        self.assertTrue(np.allclose(fep_values, expected_free_energy))
        grid, values = result.free_energy(n_points=3)
        self.assertTrue(np.allclose(grid, [0., 1., 2.]))
        self.assertTrue(np.allclose(values, expected_free_energy))
        self.assertTrue(np.allclose(result.weight_sum, n_frame * np.asarray((1., 2., 4.))))
        self.assertTrue(np.allclose(result.mean_force_standard_error, 0., atol=1e-14))

    def test_blue_moon_explicit_weights_override_column(self):
        """An explicit weight vector overrides the stored column."""
        n_frame = 6
        n_batch = 3
        cv_targets = np.asarray(((0.,), (1.,), (2.,)), dtype=np.float64)
        constraint_forces = np.broadcast_to(
            np.asarray((0., 1., 2.), dtype=np.float32)[None, :, None],
            (n_frame, n_batch, 1),
        ).copy()
        image_weights = np.broadcast_to(
            np.asarray((1., 1., 1.), dtype=np.float64)[None, :],
            (n_frame, n_batch),
        ).copy()
        path = self._path('blue_moon_override.bin')
        _write_named_md_dump(
            path,
            atomic_numbers=np.ones((n_batch, 1), dtype=np.int64),
            Fc=constraint_forces,
            integral_weights=image_weights,
        )
        results = BlueMoonCalculator(path).calculate(
            cv_values=cv_targets,
            use_fixman=False,
            integral_weights=[0.5, 1., 0.5],
        )
        self.assertEqual(len(results), 1)
        result = results[0]
        fep_values = result.make_fep()(
            result.collective_variable_path[:, 0]
        )
        self.assertTrue(np.allclose(fep_values, [0., 0.5, 2.]))
        grid, values = result.free_energy(n_points=3)
        self.assertTrue(np.allclose(grid, [0., 1., 2.]))
        self.assertTrue(np.allclose(values, [0., 0.5, 2.]))

    def test_blue_moon_rejects_varying_stored_weights(self):
        """A stored weight column that changes across frames is rejected."""
        n_frame = 6
        n_batch = 3
        cv_targets = np.asarray(((0.,), (1.,), (2.,)), dtype=np.float64)
        constraint_forces = np.ones((n_frame, n_batch, 1), dtype=np.float32)
        image_weights = np.broadcast_to(
            np.asarray((0.5, 1., 0.5), dtype=np.float64)[None, :],
            (n_frame, n_batch),
        ).copy()
        image_weights[n_frame // 2:, 0] = 0.6
        path = self._path('blue_moon_varying.bin')
        _write_named_md_dump(
            path,
            atomic_numbers=np.ones((n_batch, 1), dtype=np.int64),
            Fc=constraint_forces,
            integral_weights=image_weights,
        )
        with self.assertRaises(ValueError):
            BlueMoonCalculator(path).calculate(
                cv_values=cv_targets,
                use_fixman=False,
            )


    def test_blue_moon_masks_zero_weight_first_frame(self):
        """Zero-weight placeholder frames are masked, including NaN forces."""
        n_frame = 6
        n_batch = 2
        temperature = 300.
        cv_targets = np.asarray(((0.,), (1.,)), dtype=np.float64)
        constraint_forces = np.broadcast_to(
            np.asarray((2., 4.), dtype=np.float32)[None, :, None],
            (n_frame, n_batch, 1),
        ).copy()
        geometric_force = np.full((n_frame, n_batch, 1), 0.5, dtype=np.float32)
        weights = np.ones((n_frame, n_batch), dtype=np.float64)
        image_weights = np.broadcast_to(
            np.asarray((0.5, 0.5), dtype=np.float64)[None, :],
            (n_frame, n_batch),
        ).copy()
        # The initial dump is a zero-weight placeholder and may contain
        # uninitialized forces.
        weights[0] = 0.
        constraint_forces[0] = np.nan
        geometric_force[0] = np.nan

        path = self._path('blue_moon_zero_weight.bin')
        _write_named_md_dump(
            path,
            atomic_numbers=np.ones((n_batch, 1), dtype=np.int64),
            Fc=constraint_forces,
            G=geometric_force,
            w=weights,
            integral_weights=image_weights,
        )
        results = BlueMoonCalculator(path).calculate(
            cv_values=cv_targets,
            temperature=temperature,
            start=0,
            block_size=1,
        )
        self.assertEqual(len(results), 1)
        result = results[0]

        correction = KB_EV_PER_K * temperature * 0.5
        expected_force = np.asarray((2., 4.)) + correction
        self.assertTrue(np.allclose(result.mean_force[:, 0], expected_force))
        self.assertTrue(np.allclose(result.weight_sum, n_frame - 1))
        expected_free_energy = np.asarray((
            0.,
            0.5 * (expected_force[0] + expected_force[1]),
        ))
        fep_values = result.make_fep()(
            result.collective_variable_path[:, 0]
        )
        self.assertTrue(np.allclose(fep_values, expected_free_energy))
        self.assertTrue(np.allclose(result.mean_force_standard_error, 0.))

    def test_blue_moon_legendre_path_and_fit_order(self):
        """Gauss nodes are integrated analytically on the CV interval."""
        n_frame = 4
        n_nodes = 4
        lower = -1.
        upper = 2.
        standard_nodes, standard_weights = (
            np.polynomial.legendre.leggauss(n_nodes)
        )
        nodes = (
            0.5 * (lower + upper)
            + 0.5 * (upper - lower) * standard_nodes
        )
        integral_weights = 0.5 * (upper - lower) * standard_weights
        mean_force = 3. * nodes ** 2 - 2. * nodes + 1.
        forces = np.broadcast_to(
            mean_force[None, :, None],
            (n_frame, n_nodes, 1),
        ).copy()
        path = self._path('blue_moon_legendre.bin')
        _write_named_md_dump(
            path,
            atomic_numbers=np.ones((n_nodes, 1), dtype=np.int64),
            Fc=forces,
            integral_weights=np.broadcast_to(
                integral_weights[None, :], (n_frame, n_nodes)
            ).copy(),
        )
        results = BlueMoonCalculator(path).calculate(
            cv_values=nodes[:, None],
            use_fixman=False,
            reference_image=1,
        )
        self.assertEqual(len(results), 1)
        result = results[0]

        def antiderivative(values):
            return values ** 3 - values ** 2 + values

        expected = (
            antiderivative(nodes)
            - antiderivative(nodes[1])
        )
        fep = result.make_fep()
        self.assertTrue(np.allclose(fep(nodes), expected))

        grid, values = result.free_energy(n_points=11)
        self.assertEqual(grid.shape, (11,))
        self.assertEqual(values.shape, (11,))
        self.assertTrue(np.allclose(
            grid, np.linspace(lower, upper, 11)
        ))
        self.assertTrue(np.allclose(
            values,
            antiderivative(grid) - antiderivative(nodes[1]),
        ))

        self.assertTrue(np.allclose(
            result.make_fep(fit_order=2)(nodes), expected
        ))
        self.assertFalse(np.allclose(
            result.make_fep(fit_order=1)(nodes), expected
        ))
        self.assertTrue(np.allclose(
            result.make_fep(fit_order=n_nodes)(nodes), expected
        ))
        with self.assertWarns(RuntimeWarning):
            warned = result.make_fep(fit_order=n_nodes + 1)(nodes)
        self.assertTrue(np.allclose(warned, expected))

    def test_blue_moon_rejects_all_zero_weight_image(self):
        """An image with zero total weight is rejected explicitly."""
        n_frame = 4
        n_batch = 2
        cv_targets = np.asarray(((0.,), (1.,)), dtype=np.float64)
        constraint_forces = np.ones((n_frame, n_batch, 1), dtype=np.float32)
        weights = np.ones((n_frame, n_batch), dtype=np.float64)
        weights[:, 0] = 0.
        image_weights = np.broadcast_to(
            np.asarray((0.5, 0.5), dtype=np.float64)[None, :],
            (n_frame, n_batch),
        ).copy()
        path = self._path('blue_moon_zero_image.bin')
        _write_named_md_dump(
            path,
            atomic_numbers=np.ones((n_batch, 1), dtype=np.int64),
            Fc=constraint_forces,
            G=np.zeros_like(constraint_forces),
            w=weights,
            integral_weights=image_weights,
        )
        with self.assertRaises(ValueError) as context:
            BlueMoonCalculator(path).calculate(
                cv_values=cv_targets,
                temperature=300.,
                start=0,
            )
        self.assertIn('zero total weight', str(context.exception))


if __name__ == '__main__':
    unittest.main()
