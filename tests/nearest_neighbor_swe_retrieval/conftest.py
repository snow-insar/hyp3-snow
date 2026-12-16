"""Small synthetic inputs for the retrieval tests: a GUNW, a DEM and stand-ins for the SNOTEL and SPIReS downloads.

The synthetic GUNW holds a known SWE change field turned into phase, plus ionosphere and troposphere screens that
vary across the grid and an arbitrary phase offset, so a correct retrieval gives the SWE change field back.
"""
from datetime import datetime, timedelta, timezone

import h5py
import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin
from rasterio.warp import transform

from hyp3_snow.constants import GRIDS_GROUP, IDENTIFICATION_GROUP, RADAR_GRID_GROUP, SPEED_OF_LIGHT
from hyp3_snow.phase_to_swe import swe_change_to_phase

EPSG = 32611
X = 600000.0 + 80.0 * np.arange(24)
Y = 4870000.0 - 80.0 * np.arange(20)
ELEVATION = 1000.0
CENTER_FREQUENCY = 1.239e9
WAVELENGTH = SPEED_OF_LIGHT / CENTER_FREQUENCY
# Line of sight (east, north); with flat terrain the incidence angle is the angle of the line of sight from up
LOS_EAST, LOS_NORTH = -0.6, 0.1
INCIDENCE_ANGLE = np.arccos(np.sqrt(1 - LOS_EAST**2 - LOS_NORTH**2))
# Screens [radians]: the ionosphere rises to the east on the phase grid, the hydrostatic troposphere rises to the
# east across the radar grid (linearly, so sampling it at a pixel is exact), the wet troposphere is constant
RADAR_X = np.array([X[0] - 500, X.mean(), X[-1] + 500])
IONOSPHERE = np.broadcast_to(2.0 + 0.05 * np.arange(24), (20, 24))
TROPOSPHERE_HYDROSTATIC_AT_RADAR_X = np.array([0.2, 0.5, 0.8])
TROPOSPHERE_HYDROSTATIC = np.broadcast_to(np.interp(X, RADAR_X, TROPOSPHERE_HYDROSTATIC_AT_RADAR_X), (20, 24))
TROPOSPHERE_WET, PHASE_OFFSET = 0.1, 12.0
# The station sits in the pixel at this row and column
STATION_ROW, STATION_COLUMN = 8, 10
STATION_ID = "637"
# SWE gained per day [meters] at a pixel is this rate times the pixel's value in PATTERN
SWE_RATE = 0.002
PATTERN = 0.5 + np.add.outer(np.arange(20), np.arange(24)) / 100
FIRST_DAY = datetime(2025, 10, 1, tzinfo=timezone.utc)


def overpass(day):
    """Overpass time (UTC) on a date given as YYYY-MM-DD."""
    return datetime.fromisoformat(f"{day}T12:46:20").replace(tzinfo=timezone.utc)


def true_swe_change(start, end):
    """The SWE change [meters] field the synthetic GUNW of a pair of dates holds."""
    days = (overpass(end) - overpass(start)).days
    return SWE_RATE * days * PATTERN


@pytest.fixture
def grid():
    return {"x": X, "y": Y, "epsg": EPSG}


@pytest.fixture
def station():
    """Table of the one synthetic station, as search_snotel returns it."""
    longitude, latitude = transform(EPSG, 4326, [X[STATION_COLUMN]], [Y[STATION_ROW]])
    return pd.DataFrame({"id": [STATION_ID], "longitude": longitude, "latitude": latitude})


@pytest.fixture
def make_gunw(tmp_path):
    """Write a synthetic GUNW for a pair of dates (YYYY-MM-DD) and return its path."""

    def write(start, end):
        phase = swe_change_to_phase(true_swe_change(start, end), INCIDENCE_ANGLE, WAVELENGTH)
        phase = phase + IONOSPHERE + TROPOSPHERE_HYDROSTATIC + TROPOSPHERE_WET + PHASE_OFFSET
        path = tmp_path / f"gunw_{start}_{end}.h5"
        with h5py.File(path, "w") as gunw_file:
            gunw_file[f"{GRIDS_GROUP}/frequencyA/centerFrequency"] = CENTER_FREQUENCY
            layer = gunw_file.create_group(f"{GRIDS_GROUP}/frequencyA/unwrappedInterferogram/HH")
            layer["unwrappedPhase"] = phase.astype("float32")
            layer["coherenceMagnitude"] = np.full(phase.shape, 0.8, dtype="float32")
            layer["ionospherePhaseScreen"] = IONOSPHERE.astype("float32")
            layer["validDataMask"] = np.full(phase.shape, 3, dtype="uint8")
            # Land, subswath 1 in both acquisitions, with the interpolated ionosphere flag (bit 24) set
            gunw_file[f"{GRIDS_GROUP}/frequencyA/unwrappedInterferogram/mask"] = np.full(phase.shape, 11 + 2**24, "uint32")
            layer["xCoordinates"], layer["yCoordinates"], layer["projection"] = X, Y, EPSG

            # A coarse cube that reaches past the phase grid on every side
            radar_grid = gunw_file.create_group(RADAR_GRID_GROUP)
            cube = (3, 3, 3)
            radar_grid["heightAboveEllipsoid"] = np.array([-500.0, 1500.0, 3500.0])
            radar_grid["yCoordinates"] = np.array([Y[0] + 500, Y.mean(), Y[-1] - 500])
            radar_grid["xCoordinates"] = RADAR_X
            radar_grid["projection"] = EPSG
            radar_grid["losUnitVectorX"] = np.full(cube, LOS_EAST)
            radar_grid["losUnitVectorY"] = np.full(cube, LOS_NORTH)
            radar_grid["hydrostaticTroposphericPhaseScreen"] = np.broadcast_to(TROPOSPHERE_HYDROSTATIC_AT_RADAR_X, cube)
            radar_grid["wetTroposphericPhaseScreen"] = np.full(cube, TROPOSPHERE_WET)

            identification = gunw_file.create_group(IDENTIFICATION_GROUP)
            identification["trackNumber"], identification["frameNumber"] = 77, 24
            identification["referenceZeroDopplerStartTime"] = f"{start}T12:46:20.000000"
            identification["secondaryZeroDopplerStartTime"] = f"{end}T12:46:20.000000"
            corners_x = [X[0], X[-1], X[-1], X[0], X[0]]
            corners_y = [Y[0], Y[0], Y[-1], Y[-1], Y[0]]
            longitude, latitude = transform(EPSG, 4326, corners_x, corners_y)
            points = ", ".join(f"{lon} {lat}" for lon, lat in zip(longitude, latitude))
            identification["boundingPolygon"] = f"POLYGON (({points}))"
        return path

    return write


@pytest.fixture
def dem_path(tmp_path):
    """A flat DEM in longitude and latitude that covers the synthetic grid."""
    longitude, latitude = transform(EPSG, 4326, [X[0], X[-1]], [Y[0], Y[-1]])
    west, north, step = min(longitude) - 0.05, max(latitude) + 0.05, 0.001
    profile = {"driver": "GTiff", "dtype": "float32", "count": 1, "height": 150, "width": 150, "crs": 4326}
    path = tmp_path / "dem.tif"
    with rasterio.open(path, "w", transform=from_origin(west, north, step, step), **profile) as dem_file:
        dem_file.write(np.full((150, 150), ELEVATION, dtype="float32"), 1)
    return path


@pytest.fixture
def fake_snotel(monkeypatch, station):
    """Stand in for the SNOTEL search and download: one station whose SWE follows the synthetic field at its pixel."""

    def download_snotel(snotel_id, start_date, end_date):
        times = pd.date_range(start_date, pd.Timestamp(end_date) + pd.Timedelta(days=1), freq="h", tz="UTC")
        days = (times - FIRST_DAY) / pd.Timedelta(days=1)
        swe = SWE_RATE * days * PATTERN[STATION_ROW, STATION_COLUMN]
        return pd.DataFrame({"swe": swe, "snow_depth": 3 * swe}, index=times)

    monkeypatch.setattr("hyp3_snow.nearest_neighbor_swe_retrieval.process.search_snotel", lambda footprint: station)
    monkeypatch.setattr("hyp3_snow.phase_referencing.download_snotel", download_snotel)


@pytest.fixture
def fake_fsca(monkeypatch):
    """Stand in for SPIReS. Returns a dict to fill with a snow fraction grid per date (YYYY-MM-DD); other dates are
    fully snow covered."""
    snow_fractions = {}
    module = "hyp3_snow.nearest_neighbor_swe_retrieval.fsca"
    monkeypatch.setattr(f"{module}.download_fsca", lambda footprint, date, spires_dir: date)
    monkeypatch.setattr(f"{module}.read_fsca", lambda date: date)
    monkeypatch.setattr(
        f"{module}.fsca_on_grid",
        lambda date, x, y, epsg: snow_fractions.get(date, np.ones((len(y), len(x)), dtype="float32")),
    )
    return snow_fractions


@pytest.fixture
def swe_grid():
    """Make a (y, x) DataArray on the synthetic grid from values or one number."""

    def make(values):
        values = np.broadcast_to(np.asarray(values, dtype="float32"), (len(Y), len(X))).copy()
        return xr.DataArray(values, dims=("y", "x"), coords={"y": Y, "x": X})

    return make
