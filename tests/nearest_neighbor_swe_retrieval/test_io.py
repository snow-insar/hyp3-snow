"""Reading and writing: the GUNW reader and getters, GeoTIFFs, the DEM regrid, SNOTEL and SPIReS."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
import rasterio
import shapely
import xarray as xr
from rasterio.crs import CRS
from rasterio.warp import transform

import conftest as synthetic
from hyp3_snow.constants import METERS_PER_FOOT, METERS_PER_INCH, SPHERE_RADIUS
from hyp3_snow.io import snotel
from hyp3_snow.io.dem import dem_on_grid
from hyp3_snow.io.fsca import fsca_on_grid, read_fsca
from hyp3_snow.io.geotiff import read_geotiff, write_geotiff
from hyp3_snow.io.gunw import get_datetimes, get_footprint, get_track_frame, get_wavelength, read_gunw


def test_read_gunw_layers_and_grid(make_gunw):
    gunw = read_gunw(make_gunw("2026-01-14", "2026-02-07"))
    assert gunw.attrs["epsg"] == synthetic.EPSG
    np.testing.assert_array_equal(gunw.x, synthetic.X)
    np.testing.assert_array_equal(gunw.y, synthetic.Y)
    assert gunw.unwrapped_phase.dims == ("y", "x")
    assert gunw.unwrapped_phase.attrs["units"] == "rad"
    np.testing.assert_allclose(gunw.ionosphere, synthetic.IONOSPHERE, rtol=1e-6)
    np.testing.assert_allclose(gunw.coherence, 0.8)
    assert gunw.troposphere_wet.dims == ("radar_height", "radar_y", "radar_x")
    np.testing.assert_allclose(gunw.troposphere_wet, synthetic.TROPOSPHERE_WET, rtol=1e-6)
    np.testing.assert_allclose(gunw.troposphere_hydrostatic[0, 0], synthetic.TROPOSPHERE_HYDROSTATIC_AT_RADAR_X, rtol=1e-6)
    np.testing.assert_array_equal(gunw.radar_x, synthetic.RADAR_X)


def test_read_gunw_line_of_sight_is_a_unit_vector(make_gunw):
    gunw = read_gunw(make_gunw("2026-01-14", "2026-02-07"))
    np.testing.assert_allclose(gunw.los_east**2 + gunw.los_north**2 + gunw.los_up**2, 1)
    np.testing.assert_allclose(gunw.los_up, np.cos(synthetic.INCIDENCE_ANGLE))


def test_read_gunw_rejects_radar_grid_in_another_projection(make_gunw):
    import h5py

    from hyp3_snow.constants import RADAR_GRID_GROUP

    path = make_gunw("2026-01-14", "2026-02-07")
    with h5py.File(path, "a") as gunw_file:
        gunw_file[RADAR_GRID_GROUP]["projection"][()] = 32612
    with pytest.raises(ValueError, match="different projections"):
        read_gunw(path)


def test_read_gunw_valid_only_blanks_pixels_not_valid_in_both_acquisitions(make_gunw):
    import h5py

    from hyp3_snow.constants import GRIDS_GROUP

    path = make_gunw("2026-01-14", "2026-02-07")
    # Top row: valid in the secondary only, in the reference only, in neither, and the fill value
    with h5py.File(path, "a") as gunw_file:
        gunw_file[f"{GRIDS_GROUP}/frequencyA/unwrappedInterferogram/HH/validDataMask"][0, :4] = [1, 2, 0, 255]

    assert not np.isnan(read_gunw(path).unwrapped_phase).any()
    gunw = read_gunw(path, valid_only=True)
    for name in ("unwrapped_phase", "coherence", "ionosphere"):
        assert np.isnan(gunw[name].values[0, :4]).all()
        assert np.isfinite(gunw[name].values).sum() == 20 * 24 - 4
        assert gunw[name].dtype == "float32"
    assert gunw.unwrapped_phase.attrs["units"] == "rad"


def test_read_gunw_valid_only_uses_the_mask_subswaths_without_the_valid_mask(make_gunw):
    import h5py

    from hyp3_snow.constants import GRIDS_GROUP

    path = make_gunw("2026-01-14", "2026-02-07")
    # GUNWs from before processor P05036 have no validDataMask. Top row of mask: reference subswath 0, secondary
    # subswath 0, both 0, the fill value, then water and the ionosphere flag on samples valid in both
    with h5py.File(path, "a") as gunw_file:
        del gunw_file[f"{GRIDS_GROUP}/frequencyA/unwrappedInterferogram/HH/validDataMask"]
        mask = gunw_file[f"{GRIDS_GROUP}/frequencyA/unwrappedInterferogram/mask"]
        mask[0, :6] = [1, 10, 0, 255, 111, 12 + 2**24]

    gunw = read_gunw(path, valid_only=True)
    for name in ("unwrapped_phase", "coherence", "ionosphere"):
        assert np.isnan(gunw[name].values[0, :4]).all()
        assert np.isfinite(gunw[name].values).sum() == 20 * 24 - 4


def test_read_gunw_water_mask_blanks_water_only(make_gunw):
    import h5py

    from hyp3_snow.constants import GRIDS_GROUP

    path = make_gunw("2026-01-14", "2026-02-07")
    # Top row: water, water with the ionosphere flag, land with an anomaly flag, an invalid sample, the fill value
    with h5py.File(path, "a") as gunw_file:
        mask = gunw_file[f"{GRIDS_GROUP}/frequencyA/unwrappedInterferogram/mask"]
        mask[0, :5] = [111, 111 + 2**24, 11 + 2**8, 1, 255]

    assert not np.isnan(read_gunw(path).unwrapped_phase).any()
    gunw = read_gunw(path, water_mask=True)
    for name in ("unwrapped_phase", "coherence", "ionosphere"):
        np.testing.assert_array_equal(np.isnan(gunw[name].values[0, :5]), [True, True, False, False, False])
        assert np.isfinite(gunw[name].values).sum() == 20 * 24 - 2


def test_gunw_getters(make_gunw):
    path = make_gunw("2026-01-14", "2026-02-07")
    assert get_wavelength(path) == pytest.approx(0.24196, abs=1e-5)
    assert get_track_frame(path) == (77, 24)
    assert get_datetimes(path) == (
        datetime(2026, 1, 14, 12, 46, 20, tzinfo=timezone.utc),
        datetime(2026, 2, 7, 12, 46, 20, tzinfo=timezone.utc),
    )
    # The footprint is in longitude and latitude and holds the middle of the grid
    longitude, latitude = transform(synthetic.EPSG, 4326, [synthetic.X.mean()], [synthetic.Y.mean()])
    assert get_footprint(path).contains(shapely.Point(longitude[0], latitude[0]))


def test_geotiff_round_trip(tmp_path, swe_grid):
    data = swe_grid(np.random.default_rng(0).normal(size=(20, 24)))
    data[3, 4] = np.nan
    tags = {"start_date": "2026-01-14", "end_date": "2026-02-07"}
    path = write_geotiff(data, synthetic.EPSG, tmp_path / "nested" / "out.tif", tags)

    back = read_geotiff(path)
    np.testing.assert_array_equal(back.values, data.values)
    np.testing.assert_array_equal(back.x, synthetic.X)
    np.testing.assert_array_equal(back.y, synthetic.Y)
    assert back.dtype == "float32"
    assert back.attrs["epsg"] == synthetic.EPSG
    assert back.attrs["start_date"] == "2026-01-14" and back.attrs["end_date"] == "2026-02-07"


def test_geotiff_is_cloud_optimized_with_nan_nodata(tmp_path, swe_grid):
    path = write_geotiff(swe_grid(1.0), synthetic.EPSG, tmp_path / "out.tif")
    with rasterio.open(path) as tif:
        assert tif.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
        assert np.isnan(tif.nodata)
        assert tif.crs.to_epsg() == synthetic.EPSG
        assert tif.res == (80.0, 80.0)


def test_dem_on_grid(dem_path, grid):
    elevation = dem_on_grid(dem_path, **grid)
    assert elevation.dims == ("y", "x") and elevation.shape == (20, 24)
    np.testing.assert_allclose(elevation, synthetic.ELEVATION)


def awdb(url, params=None):
    """Stand in for the NRCS web service: one station list and one station's hourly data."""
    if url.endswith("/stations"):
        inside = {"stationId": "637", "name": "Inside", "stateCode": "ID", "longitude": -115.5, "latitude": 43.5}
        outside = {"stationId": "1", "name": "Outside", "stateCode": "ID", "longitude": -110.0, "latitude": 43.5}
        return [inside | {"elevation": 6000, "dataTimeZone": -8}, outside | {"elevation": 5000, "dataTimeZone": -8}]
    # SWE comes out of time order, and the second snow depth reading is missing
    swe = [{"date": "2026-02-07 05:00", "value": 10.1}, {"date": "2026-02-07 04:00", "value": 10.0}]
    snow_depth = [{"date": "2026-02-07 04:00", "value": 30.0}, {"date": "2026-02-07 05:00"}]
    elements = [("WTEQ", swe), ("SNWD", snow_depth)]
    return [{"data": [{"stationElement": {"elementCode": c, "storedUnitCode": "in"}, "values": v} for c, v in elements]}]


def test_search_snotel_keeps_stations_inside_and_converts_feet(monkeypatch):
    monkeypatch.setattr(snotel, "fetch_json", awdb)
    stations = snotel.search_snotel(shapely.box(-116, 43, -115, 44))
    assert list(stations.id) == ["637"]
    assert stations.elevation[0] == pytest.approx(6000 * METERS_PER_FOOT)


def test_download_snotel_converts_inches_and_local_time(monkeypatch):
    monkeypatch.setattr(snotel, "fetch_json", awdb)
    data = snotel.download_snotel(637, "2026-02-07", "2026-02-07")
    # 04:00 at UTC-8 is 12:00 UTC, and the rows come back in time order
    assert list(data.index) == [pd.Timestamp("2026-02-07 12:00", tz="UTC"), pd.Timestamp("2026-02-07 13:00", tz="UTC")]
    assert data.swe.iloc[0] == pytest.approx(10.0 * METERS_PER_INCH)
    assert data.swe.iloc[1] == pytest.approx(10.1 * METERS_PER_INCH)
    assert data.snow_depth.iloc[0] == pytest.approx(30.0 * METERS_PER_INCH)
    assert np.isnan(data.snow_depth.iloc[1])


def test_download_snotel_rejects_other_units(monkeypatch):
    def millimeters(url, params=None):
        answer = awdb(url, params)
        if not url.endswith("/stations"):
            answer[0]["data"][0]["stationElement"]["storedUnitCode"] = "mm"
        return answer

    monkeypatch.setattr(snotel, "fetch_json", millimeters)
    with pytest.raises(ValueError, match="not stored in inches"):
        snotel.download_snotel(637, "2026-02-07", "2026-02-07")


@pytest.fixture
def spires_path(tmp_path):
    """A SPIReS-like file on the sinusoidal grid around the synthetic grid: no snow in its west half, 50 percent in its
    east half, and one fill pixel. The line between the halves runs through the middle of the synthetic grid, at a
    slant, because the sinusoidal grid is sheared against UTM there."""
    sinusoidal = CRS.from_proj4(f"+proj=sinu +R={SPHERE_RADIUS} +units=m +no_defs")
    center_x, center_y = transform(synthetic.EPSG, sinusoidal, [synthetic.X.mean()], [synthetic.Y.mean()])
    x = center_x[0] + 463.3127 * (np.arange(40) - 19.5)
    y = center_y[0] - 463.3127 * (np.arange(40) - 19.5)
    percent = np.zeros((1, 40, 40))
    percent[:, :, 20:] = 50
    percent[0, 0, 0] = np.nan
    snow_fraction = xr.DataArray(percent, dims=("time", "y", "x"), attrs={"grid_mapping": "crs"})
    crs = xr.DataArray(0, attrs={"crs_wkt": sinusoidal.to_wkt(), "grid_mapping_name": "sinusoidal"})
    dataset = xr.Dataset({"snow_fraction": snow_fraction, "crs": crs}, coords={"time": [0], "y": y, "x": x})
    path = tmp_path / "spires.nc"
    dataset.to_netcdf(path, encoding={"snow_fraction": {"dtype": "uint8", "_FillValue": 255}})
    return path


def test_read_fsca_gives_a_fraction(spires_path):
    fraction = read_fsca([spires_path])
    assert fraction.dims == ("y", "x")
    assert float(fraction.max()) == pytest.approx(0.5)
    assert float(fraction.min()) == 0
    assert np.isnan(fraction.values[0, 0])


def test_fsca_on_grid_is_zero_only_where_all_source_pixels_are(spires_path, grid):
    on_grid = fsca_on_grid(read_fsca([spires_path]), **grid)
    assert on_grid.shape == (20, 24)
    on_grid = np.asarray(on_grid)
    # The south-west corner lies in the snow-free half and the north-east corner in the half with snow
    assert (on_grid[-3:, :3] == 0).all()
    np.testing.assert_allclose(on_grid[:3, -3:], 0.5)
    # Pixels on the line between the halves are a mean of the two, so neither 0 nor 0.5
    assert ((on_grid > 0) & (on_grid < 0.5)).any()
    assert ((on_grid >= 0) & (on_grid <= 0.5)).all()
