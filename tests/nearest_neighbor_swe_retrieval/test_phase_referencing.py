"""Referencing phase to SNOTEL stations."""
import numpy as np
import pandas as pd
import pytest
from rasterio.warp import transform

import conftest as synthetic
from hyp3_snow.phase_referencing import phase_at_stations, reference_phase, reference_using_all_snotels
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


def test_reference_phase_shifts_by_the_median_offset(swe_grid):
    # Offsets of 1, 2 and 9; the station with no measured phase is left out
    referenced = reference_phase(swe_grid(10.0), [1.5, 3.0, 9.0, np.nan], [0.5, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(referenced, 8.0)


def test_reference_phase_raises_with_no_usable_station(swe_grid):
    with pytest.raises(ValueError, match="No SNOTEL station"):
        reference_phase(swe_grid(10.0), [np.nan, 2.0], [1.0, np.nan])


def test_reference_using_all_snotels_removes_the_offset(swe_grid, station, fake_snotel):
    times = (synthetic.overpass("2026-01-14"), synthetic.overpass("2026-02-07"))
    true_phase = swe_change_to_phase(synthetic.true_swe_change("2026-01-14", "2026-02-07"), 0.6, synthetic.WAVELENGTH)
    referenced = reference_using_all_snotels(
        swe_grid(true_phase + 7.0), swe_grid(0.6), station, times, synthetic.WAVELENGTH, synthetic.EPSG
    )
    np.testing.assert_allclose(referenced, true_phase, atol=1e-4)


def test_reference_using_all_snotels_needs_a_reading_near_each_overpass(monkeypatch, swe_grid, station):
    # The station's only readings are a day before the second overpass
    times = (synthetic.overpass("2026-01-14"), synthetic.overpass("2026-02-07"))
    index = pd.DatetimeIndex([times[0], times[1] - pd.Timedelta(days=1)])
    readings = pd.DataFrame({"swe": [0.1, 0.2]}, index=index)
    monkeypatch.setattr("hyp3_snow.phase_referencing.download_snotel", lambda *args: readings)
    with pytest.raises(ValueError, match="No SNOTEL station"):
        reference_using_all_snotels(swe_grid(1.0), swe_grid(0.6), station, times, synthetic.WAVELENGTH, synthetic.EPSG)
