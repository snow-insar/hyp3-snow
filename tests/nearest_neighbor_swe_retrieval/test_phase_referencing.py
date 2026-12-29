"""Referencing phase to SNOTEL stations."""
import numpy as np
import pandas as pd
import pytest
from rasterio.warp import transform

import conftest as synthetic
from hyp3_snow.phase_referencing import phase_at_stations, snotel_phase_offsets
from hyp3_snow.phase_to_swe import swe_change_to_phase


def lonlat(x, y):
    longitude, latitude = transform(synthetic.EPSG, 4326, [x], [y])
    return longitude, latitude


def test_phase_at_stations_is_the_3_by_3_median(swe_grid):
    phase = swe_grid(np.arange(20 * 24).reshape(20, 24))
    # A station off the pixel center but still inside the pixel at row 8, column 10
    at_station = phase_at_stations(phase, *lonlat(synthetic.X[10] + 30, synthetic.Y[8] - 30), synthetic.EPSG)
    assert at_station[0] == np.median(phase.values[7:10, 9:12])


def test_phase_at_stations_leaves_out_missing_pixels(swe_grid):
    values = np.zeros((20, 24))
    values[7:10, 9:12] = [[1, 2, 3], [4, np.nan, 6], [7, 8, 90]]
    at_station = phase_at_stations(swe_grid(values), *lonlat(synthetic.X[10], synthetic.Y[8]), synthetic.EPSG)
    assert at_station[0] == np.median([1, 2, 3, 4, 6, 7, 8, 90])


def test_phase_at_stations_at_the_grid_corner(swe_grid):
    phase = swe_grid(np.arange(20 * 24).reshape(20, 24))
    at_station = phase_at_stations(phase, *lonlat(synthetic.X[0], synthetic.Y[0]), synthetic.EPSG)
    assert at_station[0] == np.median(phase.values[:2, :2])


def test_phase_at_stations_is_nan_off_the_grid_or_with_no_phase(swe_grid):
    off_grid = phase_at_stations(swe_grid(1.0), *lonlat(synthetic.X[0] - 200, synthetic.Y[8]), synthetic.EPSG)
    no_phase = phase_at_stations(swe_grid(np.nan), *lonlat(synthetic.X[10], synthetic.Y[8]), synthetic.EPSG)
    assert np.isnan(off_grid[0]) and np.isnan(no_phase[0])


def test_snotel_phase_offsets_are_measured_minus_expected(swe_grid, station, fake_snotel):
    times = (synthetic.overpass("2026-01-14"), synthetic.overpass("2026-02-07"))
    true_phase = swe_change_to_phase(synthetic.true_swe_change("2026-01-14", "2026-02-07"), 0.6, synthetic.WAVELENGTH)
    # A phase that is 7 rad above what the station's SWE change predicts
    offsets = snotel_phase_offsets(
        swe_grid(true_phase + 7.0), swe_grid(0.6), station, times, synthetic.WAVELENGTH, synthetic.EPSG
    )
    np.testing.assert_allclose(offsets, [7.0], atol=1e-4)


def test_snotel_phase_offsets_leave_out_a_station_with_no_phase(swe_grid, station, fake_snotel):
    times = (synthetic.overpass("2026-01-14"), synthetic.overpass("2026-02-07"))
    # The same station twice, the second moved off the grid where there is no measured phase
    off_grid = station.assign(longitude=station.longitude + 1.0)
    offsets = snotel_phase_offsets(
        swe_grid(3.0), swe_grid(0.6), pd.concat([station, off_grid]), times, synthetic.WAVELENGTH, synthetic.EPSG
    )
    assert offsets.shape == (1,)


def test_snotel_phase_offsets_need_a_reading_near_each_overpass(monkeypatch, swe_grid, station):
    # The station's only readings are a day before the second overpass
    times = (synthetic.overpass("2026-01-14"), synthetic.overpass("2026-02-07"))
    index = pd.DatetimeIndex([times[0], times[1] - pd.Timedelta(days=1)])
    readings = pd.DataFrame({"swe": [0.1, 0.2]}, index=index)
    monkeypatch.setattr("hyp3_snow.phase_referencing.download_snotel", lambda *args: readings)
    with pytest.raises(ValueError, match="No SNOTEL station"):
        snotel_phase_offsets(swe_grid(1.0), swe_grid(0.6), station, times, synthetic.WAVELENGTH, synthetic.EPSG)
