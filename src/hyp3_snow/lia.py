"""Local incidence angle from a DEM and the line-of-sight vectors of a NISAR GUNW."""

import numpy as np
import xarray as xr


def local_incidence_angle(elevation, gunw):
    """Angle [radians] between the line of sight and the terrain normal, on the phase grid of `gunw`.

    `elevation` [meters] is on the ('y', 'x') grid of `gunw`, the Dataset from `hyp3_snow.io.gunw.read_gunw`.
    Pixels outside the GUNW's radar grid are NaN.
    """
    # Unit normal of the terrain (east, north, up) from the elevation slopes
    slope_north, slope_east = np.gradient(elevation.values, elevation.y.values, elevation.x.values)
    normal = np.stack([-slope_east, -slope_north, np.ones_like(slope_east)])
    normal /= np.sqrt((normal**2).sum(axis=0))

    # Line of sight at each pixel: the radar grid cube sampled at the pixel's position and elevation
    at_surface = {'radar_height': elevation, 'radar_y': elevation.y, 'radar_x': elevation.x}
    los = [gunw[name].interp(at_surface).values for name in ('los_east', 'los_north', 'los_up')]

    cosine = sum(n * l for n, l in zip(normal, los))
    angle = np.arccos(np.clip(cosine, -1, 1)).astype('float32')
    return xr.DataArray(angle, dims=('y', 'x'), coords={'y': elevation.y, 'x': elevation.x}, attrs={'units': 'rad'})
