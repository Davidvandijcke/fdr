import numpy as np
import pytest
import torch

from FDR import FDR


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("channels", [0, 1, 2])
def test_empty_cells_use_nearest_observation_at_center(dimension, channels, monkeypatch):
    monkeypatch.setattr("FDR.main.setDevice", lambda: torch.device("cpu"))
    x = np.array([[0., 0., 0.], [.19, .13, .21], [.23, .22, .14],
                  [.78, .80, .72], [1., 1., 1.]])[:, :dimension]
    y = np.array([10., 12., 17., 25., 38.])
    if channels:
        y = np.column_stack((y, y[::-1]))[:, :channels]
    grid = np.repeat(4, dimension)
    model = FDR(y, x, grid_n=grid, CI=False)
    historical = FDR(y, x, grid_n=grid, CI=False, legacy_empty_cell_offset=True)
    cell = np.minimum((4*x).astype(int), 3)
    expect, prior = [], []
    for index in np.ndindex(*grid):
        here = (cell==index).all(axis=1)
        if here.any():
            mean = y[here].mean(axis=0)
            expect.append(mean)
            prior.append(mean)
        else:
            center = (np.asarray(index)+.5)/4
            old_location = (np.asarray(index)-.5)/4
            expect.append(y[np.argmin(np.sum((x-center)**2,axis=1))])
            prior.append(y[np.argmin(np.sum((x-old_location)**2,axis=1))])
    unscale = lambda fitted: (fitted.grid_y*np.ptp(y,axis=0)+np.min(y,axis=0)).reshape(len(expect),-1)
    np.testing.assert_allclose(unscale(model), np.asarray(expect).reshape(len(expect),-1))
    np.testing.assert_allclose(unscale(historical), np.asarray(prior).reshape(len(expect),-1))
    assert not np.array_equal(expect,prior)


def test_historical_fill_for_legacy_and_saved_models(monkeypatch):
    monkeypatch.setattr("FDR.main.setDevice", lambda: torch.device("cpu"))
    x = np.array([0., .19, .23, .78, 1.])
    y = np.array([10., 12., 17., 25., 38.])
    legacy = FDR(y,x,grid_n=np.array([4]),CI=False,legacy_jump_projection=True)
    centered = FDR(y,x,grid_n=np.array([4]),CI=False,legacy_jump_projection=True,legacy_empty_cell_offset=False)
    assert legacy.legacy_empty_cell_offset and not centered.legacy_empty_cell_offset
    assert not np.array_equal(legacy.grid_y, centered.grid_y)
    del legacy.legacy_empty_cell_offset
    _, _, saved = legacy.castDataToGridSmooth(legacy.X,legacy.Y)
    np.testing.assert_allclose(saved,legacy.grid_y*np.ptp(y)+y.min())
