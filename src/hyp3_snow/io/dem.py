"""Get the NISAR DEM, the DEM the NISAR products are processed against."""

import os
import tempfile
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds

from hyp3_snow.constants import DEM_RESAMPLING, NISAR_DEM_URL
from hyp3_snow.io.fetch import retry
from hyp3_snow.io.gunw import read_gunw


def fetch_nisar_dem(bounds, epsg, out_path, buffer=0.05):
    """Write the NISAR DEM covering `bounds` to a GeoTIFF and return its path.

    `bounds` is (x_min, y_min, x_max, y_max) in projection `epsg`. The DEM stays on its own EPSG:4326 pixels, cut to
    the bounds plus `buffer` degrees, with no resampling. Needs Earthdata Login credentials for urs.earthdata.nasa.gov
    in ~/.netrc.
    """
    west, south, east, north = transform_bounds(epsg, 4326, *bounds)

    # Earthdata Login redirects need a cookie file to keep the session
    cookies = os.path.join(tempfile.gettempdir(), 'hyp3_snow_earthdata_cookies.txt')
    env = rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_COOKIEFILE=cookies, GDAL_HTTP_COOKIEJAR=cookies)
    with env, rasterio.open(f'/vsicurl/{NISAR_DEM_URL}') as dem_file:
        # Window of whole DEM pixels over the buffered extent
        window = from_bounds(west - buffer, south - buffer, east + buffer, north + buffer, dem_file.transform)
        window = window.round_offsets().round_lengths()
        elevation = dem_file.read(1, window=window)
        profile = dem_file.profile | {
            'driver': 'GTiff',
            'height': elevation.shape[0],
            'width': elevation.shape[1],
            'transform': dem_file.window_transform(window),
        }

    if not (elevation.min() > -500 and elevation.max() < 9000):
        raise ValueError('NISAR DEM heights are not plausible in meters')

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, 'w', **profile) as out_file:
        out_file.write(elevation, 1)
    return out_path


def get_dem_for_gunw(gunw_path, dem_path):
    """Fetch the NISAR DEM over the grid of a GUNW to `dem_path`, unless that file is already there. Returns the path."""
    dem_path = Path(dem_path)
    if not dem_path.exists():
        gunw = read_gunw(gunw_path)
        bounds = (gunw.x.min().item(), gunw.y.min().item(), gunw.x.max().item(), gunw.y.max().item())
        retry(fetch_nisar_dem, bounds, gunw.attrs['epsg'], dem_path)
    return dem_path


def dem_on_grid(dem_path, x, y, epsg):
    """Read a DEM onto the regular grid with pixel centers `x` and `y` [meters] in projection `epsg`.

    The DEM is resampled with the method named by `DEM_RESAMPLING` in `hyp3_snow.constants`.
    """
    dx, dy = x[1] - x[0], y[0] - y[1]
    transform = from_origin(x[0] - dx / 2, y[0] + dy / 2, dx, dy)
    elevation = np.full((len(y), len(x)), np.nan, dtype='float32')
    with rasterio.open(dem_path) as dem_file:
        reproject(
            rasterio.band(dem_file, 1),
            elevation,
            dst_transform=transform,
            dst_crs=epsg,
            dst_nodata=np.nan,
            resampling=Resampling[DEM_RESAMPLING],
        )
    return xr.DataArray(elevation, dims=('y', 'x'), coords={'y': y, 'x': x}, attrs={'units': 'm'})
