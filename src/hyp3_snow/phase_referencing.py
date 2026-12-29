"""Reference InSAR phase to SNOTEL stations."""

import logging

import numpy as np
import pandas as pd
from rasterio.warp import transform

from hyp3_snow.constants import SNOTEL_TIME_TOLERANCE
from hyp3_snow.io.snotel import download_snotel
from hyp3_snow.phase_to_swe import swe_change_to_phase

log = logging.getLogger(__name__)


def phase_at_stations(phase, longitude, latitude, epsg):
    """Median phase [radians] of the 3 by 3 pixels around each station, NaN for a station outside the grid.

    `phase` is on a ('y', 'x') grid in projection `epsg`; `longitude` and `latitude` are in degrees. Pixels with no
    phase are left out of the median.
    """
    station_x, station_y = transform(4326, epsg, list(longitude), list(latitude))
    grid_x, grid_y = phase.x.values, phase.y.values
    half_x, half_y = abs(grid_x[1] - grid_x[0]) / 2, abs(grid_y[1] - grid_y[0]) / 2
    at_stations = []
    for x, y in zip(station_x, station_y):
        # Row and column of the pixel holding the station
        row, column = np.abs(grid_y - y).argmin(), np.abs(grid_x - x).argmin()
        if abs(grid_y[row] - y) > half_y or abs(grid_x[column] - x) > half_x:
            at_stations.append(np.nan)
            continue
        window = phase.values[max(row - 1, 0) : row + 2, max(column - 1, 0) : column + 2]
        at_stations.append(np.nanmedian(window) if np.isfinite(window).any() else np.nan)
    return np.array(at_stations)


def snotel_phase_offsets(phase, incidence_angle, stations, times, wavelength, epsg):
    """Phase measured at each SNOTEL station minus the phase its SWE change predicts [radians].

    `phase` is on a ('y', 'x') grid in projection `epsg`, `stations` is the table from search_snotel, `times` the two
    overpass times (UTC) and `incidence_angle` the local incidence angle [radians] on the phase grid. Stations with
    no measured or no expected phase are left out; with none left there is nothing to reference the phase to.
    Subtracting the median of the offsets from the phase references it to the stations.
    """
    # SWE change at each station between the hourly readings nearest the two overpasses, NaN if either is too far.
    # The download is padded a day each side because the station's dates are local, not UTC.
    day, tolerance = pd.Timedelta(days=1), pd.Timedelta(hours=SNOTEL_TIME_TOLERANCE)
    station_swe_change = []
    for station_id in stations.id:
        swe = download_snotel(station_id, f'{times[0] - day:%Y-%m-%d}', f'{times[1] + day:%Y-%m-%d}').swe.dropna()
        swe1, swe2 = swe.reindex(times, method='nearest', tolerance=tolerance)
        station_swe_change.append(swe2 - swe1)

    # Measured phase at the stations against the phase their SWE changes predict
    position = (stations.longitude, stations.latitude, epsg)
    station_phase = phase_at_stations(phase, *position)
    station_incidence_angle = phase_at_stations(incidence_angle, *position)
    expected_phase = swe_change_to_phase(np.array(station_swe_change), station_incidence_angle, wavelength)
    offsets = station_phase - expected_phase
    offsets = offsets[np.isfinite(offsets)]
    if offsets.size == 0:
        raise ValueError('No SNOTEL station has both a measured and an expected phase to reference to')
    log.info('%d of %d SNOTEL stations have a phase offset', offsets.size, len(stations))
    return offsets
