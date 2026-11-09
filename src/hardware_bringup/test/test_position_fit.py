"""Partial measured surfaces must change translation without changing shape."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location(
    'position_fit', Path(__file__).parents[1] / 'scripts/position_fit.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
PositionFit = module.PositionFit


def cylinder(radius=0.04, height=0.094):
    angle, z = np.meshgrid(np.linspace(-np.pi, np.pi, 160, endpoint=False), np.linspace(0, height, 45))
    model = np.column_stack((radius * np.cos(angle.ravel()), radius * np.sin(angle.ravel()), z.ravel()))
    normals = np.column_stack((np.cos(angle.ravel()), np.sin(angle.ravel()), np.zeros(angle.size)))
    return model, normals


def test_partial_cylinder_recovers_xy_and_preserves_weak_height_seed():
    model, normals = cylinder()
    fit = PositionFit(model, normals)
    truth = np.array([0.55, -0.3, 0.015])
    visible = model[(model[:, 0] > 0.005) & (model[:, 2] > .025) & (model[:, 2] < .075)]
    observed = visible + truth
    seed = truth + [.014, -.012, .006]
    result = fit.fit(observed, seed)
    assert result is not None
    np.testing.assert_allclose(result[:2], truth[:2], atol=2e-4)
    assert result[2] == seed[2]


def test_partial_basket_with_base_recovers_xyz_despite_outliers():
    model, normals = cylinder(radius=.022, height=.043)
    x, y = np.meshgrid(np.linspace(-.02, .02, 30), np.linspace(-.02, .02, 30))
    base = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    base = base[np.linalg.norm(base[:, :2], axis=1) < .02]
    model = np.vstack((model, base))
    normals = np.vstack((normals, np.tile([0., 0., 1.], (len(base), 1))))
    fit = PositionFit(model, normals)
    visible = np.concatenate((model[(model[:, 0] > .002) & (model[:, 2] > .005)], base))
    truth = np.array([.4, -.2, .02])
    rng = np.random.default_rng(4)
    observed = visible + truth + rng.normal(0, .0002, visible.shape)
    observed = np.vstack((observed, rng.uniform(1, 2, (150, 3))))
    result = fit.fit(observed, truth + [.008, -.006, .004])
    assert result is not None
    np.testing.assert_allclose(result, truth, atol=7e-4)


def test_sparse_invalid_or_unrelated_observations_are_rejected():
    model, normals = cylinder()
    fit = PositionFit(model, normals)
    assert fit.fit(model[:10], [0, 0, 0]) is None
    assert fit.fit(np.full((50, 3), np.nan), [0, 0, 0]) is None
    assert fit.fit(model, [np.nan, 0, 0]) is None
    assert fit.fit(np.zeros((100, 2)), [0, 0, 0]) is None
    assert fit.fit(model + [1, 1, 1], [0, 0, 0]) is None


def test_normal_estimation_and_bad_models():
    model, _ = cylinder()
    fit = PositionFit(model)
    truth = np.array([.2, .1, 0.])
    result = fit.fit(model[model[:, 0] > .01] + truth, truth + [.006, -.005, 0])
    assert result is not None
    np.testing.assert_allclose(result[:2], truth[:2], atol=3e-4)
    with pytest.raises(ValueError):
        PositionFit(np.full((50, 3), np.nan))
    with pytest.raises(ValueError):
        PositionFit(model, np.zeros_like(model))
