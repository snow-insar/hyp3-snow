"""The NISAR phase that the SWE retrievals start from: one GUNW's phase, corrected and referenced to SNOTEL."""
import numpy as np
import shapely
import xarray as xr
from rasterio.warp import transform_bounds

from hyp3_snow.gunw_corrections import remove_ionosphere, remove_troposphere
from hyp3_snow.io.dem import dem_on_grid
from hyp3_snow.io.gunw import get_datetimes, get_footprint, get_wavelength, read_gunw
from hyp3_snow.io.snotel import search_snotel
from hyp3_snow.lia import local_incidence_angle
from hyp3_snow.phase_referencing import snotel_phase_offsets


def get_referenced_nisar_phase(gunw_path, dem_path, bounds=None):
    """Dataset on the GUNW's (y, x) grid with the NISAR phase of the pair and what goes with it.

        phase            GUNW phase with its ionosphere and troposphere screens removed, referenced to the SNOTEL
                         stations in the footprint [radians]
        incidence_angle  local incidence angle [radians]
        coherence        coherence magnitude of the GUNW

    The attrs hold the grid's EPSG code, the wavelength [meters], the times of the reference and the secondary pass
    (UTC, as text), the footprint (longitude and latitude, as WKT) and `station_offsets` [radians], the phase
    measured minus the phase expected at each SNOTEL station, before their median was taken off the phase. Phase is
    reference minus secondary, so more snow is positive phase. NaN where there is no phase and where the GUNW marks
    a pixel as not valid or as water.

    With `bounds` (lon_min, lat_min, lon_max, lat_max) [degrees], the GUNW is cut to that box before anything else, so
    the result is on the part of the grid inside the box and only the SNOTEL stations inside it reference the phase.
    """
    # Read the GUNW, with phase only on land where both acquisitions are valid: its layers, grid, wavelength,
    # footprint and the two overpass times (UTC)
    gunw = read_gunw(gunw_path, valid_only=True, water_mask=True)
    x, y, epsg = gunw.x.values, gunw.y.values, gunw.attrs["epsg"]
    wavelength = get_wavelength(gunw_path)
    footprint = get_footprint(gunw_path)
    times = get_datetimes(gunw_path)

    # Cut the phase grid (y runs north to south) and the footprint to the box; the coarse radar grid stays whole
    if bounds is not None:
        x_min, y_min, x_max, y_max = transform_bounds(4326, epsg, *bounds)
        gunw = gunw.sel(x=slice(x_min, x_max), y=slice(y_max, y_min))
        if gunw.x.size < 2 or gunw.y.size < 2:
            raise ValueError(f"The bounds {bounds} do not overlap the GUNW")
        x, y = gunw.x.values, gunw.y.values
        footprint = footprint.intersection(shapely.box(*bounds))

    # Terrain on the phase grid, then the phase with the GUNW's own atmosphere screens taken out
    elevation = dem_on_grid(dem_path, x, y, epsg)
    incidence_angle = local_incidence_angle(elevation, gunw)
    phase = remove_ionosphere(gunw.unwrapped_phase, gunw)
    phase = remove_troposphere(phase, gunw, elevation)

    # SNOTEL stations in the footprint; without one there is nothing to reference the phase to
    stations = search_snotel(footprint)
    if stations.empty:
        raise ValueError("No SNOTEL station in the GUNW footprint to reference the phase to")

    # Shift the whole phase so that, at the stations, it agrees with the phase their SWE changes predict: the
    # median, over the stations, of the measured phase minus the expected phase is taken off
    station_offsets = snotel_phase_offsets(phase, incidence_angle, stations, times, wavelength, epsg)
    phase = phase - np.median(station_offsets)

    return xr.Dataset(
        dict(phase=phase, incidence_angle=incidence_angle, coherence=gunw.coherence),
        attrs=dict(epsg=epsg, wavelength=wavelength, reference=f"{times[0]:%Y-%m-%dT%H:%M:%S}",
                   secondary=f"{times[1]:%Y-%m-%dT%H:%M:%S}", footprint=footprint.wkt,
                   station_offsets=station_offsets),
    )
