"""Download and read SPIReS daily MODIS fractional snow-covered area from NSIDC Snow Today."""

import math
import urllib.request
from pathlib import Path

import numpy as np
import shapely
import xarray as xr
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from hyp3_snow.constants import SPHERE_RADIUS, SPIRES_URL, TILE_SIZE
from hyp3_snow.io.fetch import fetch_file, retry


def _to_sinusoidal(lonlat):
    """Project an array of (longitude, latitude) in degrees to MODIS sinusoidal (x, y) in meters."""
    lon, lat = np.radians(lonlat[:, 0]), np.radians(lonlat[:, 1])
    return np.column_stack([SPHERE_RADIUS * lon * np.cos(lat), SPHERE_RADIUS * lat])


def download_fsca(geometry, date, out_dir):
    """Download the SPIReS tiles covering a shapely geometry (longitude and latitude) for one day.

    `date` is YYYY-MM-DD. Days through 2025-09-30 come from SPIRES_HIST_V01 (MODIS Terra), days through 2026-11-30
    from SPIRES_NRT_V02 (MODIS Terra) and later days from PROVISIONAL_NRT_V03 (VIIRS NOAA-20), which are different
    versions of the algorithm. A V03 day is taken from its final file when there is one, else its provisional file.
    Files already in `out_dir` are kept. Returns the file paths.
    """
    # MODIS tile columns (h) and rows (v) spanned by the geometry on the sinusoidal grid
    west, south, east, north = shapely.transform(geometry, _to_sinusoidal).bounds
    columns = range(math.floor(west / TILE_SIZE) + 18, math.floor(east / TILE_SIZE) + 19)
    rows = range(8 - math.floor(north / TILE_SIZE), 9 - math.floor(south / TILE_SIZE))

    out_dir = Path(out_dir)
    day = date.replace('-', '')
    paths = []
    for column in columns:
        for row in rows:
            tile = f'h{column:02d}v{row:02d}'
            if date <= '2025-09-30':
                name = f'SPIRES_HIST_{tile}_MOD09GA061_{day}_V1.0.nc'
                paths.append(fetch_file(f'{SPIRES_URL}/SPIRES_HIST_V01/{tile}/{date[:4]}/{name}', out_dir / name))
            elif date <= '2026-11-30':
                name = f'SPIRES_NRT_{tile}_MOD09GA061_{day}_V2.0.nc'
                paths.append(fetch_file(f'{SPIRES_URL}/SPIRES_NRT_V02/{tile}/{date[:4]}/{name}', out_dir / name))
            else:
                paths.append(_fetch_v03(tile, date, out_dir))
    return paths


def _fetch_v03(tile, date, out_dir):
    """Download one V03 tile and day, the final file if NSIDC has issued it, else the provisional one."""
    folder = f'{SPIRES_URL}/PROVISIONAL_NRT_V03/{tile}/{date[:4]}'
    stem = f'PROTOTYPE_NRT_{tile}_VJ109GA002_{date.replace("-", "")}_V3.0'
    # List the folder once rather than letting a missing final file use up the download retries
    names = retry(lambda: urllib.request.urlopen(f'{folder}/', timeout=120).read().decode().split())
    for issue in ('final', 'provisional'):
        name = f'{stem}_{issue}.nc'
        if name in names:
            return fetch_file(f'{folder}/{name}', out_dir / name)
    raise FileNotFoundError(f'No SPIReS V03 file for {tile} on {date} in {folder}')


def read_fsca(paths):
    """Read on-the-ground snow fraction (0 to 1) from SPIReS files of one day, joined across tiles.

    The result is on the MODIS sinusoidal grid, x and y in meters, with the projection in the `crs` coordinate.
    A fraction of 0 means below the product's 10 percent detection floor, not snow free.
    """
    tiles = [xr.open_dataset(path, decode_coords='all').snow_fraction.isel(time=0, drop=True) for path in paths]
    # Stored as percent of the pixel; the fill value is already NaN
    fraction = (xr.combine_by_coords(tiles).snow_fraction * 0.01).astype('float32')
    if not (fraction.min() >= 0 and fraction.max() <= 1):
        raise ValueError('SPIReS snow fraction is not between 0 and 1')
    fraction.attrs.update(units='1', valid_range=[0, 1])
    return fraction


def fsca_on_grid(fraction, x, y, epsg):
    """Regrid snow fraction from `read_fsca` onto the regular grid with pixel centers `x` and `y` in projection `epsg`.

    Each output pixel is the mean of the snow fraction pixels it overlaps, so it is 0 only where all of them are 0.
    """
    source_x, source_y = fraction.x.values, fraction.y.values
    source_dx, source_dy = source_x[1] - source_x[0], source_y[0] - source_y[1]
    dx, dy = x[1] - x[0], y[0] - y[1]
    on_grid = np.full((len(y), len(x)), np.nan, dtype='float32')
    reproject(
        fraction.values,
        on_grid,
        src_transform=from_origin(source_x[0] - source_dx / 2, source_y[0] + source_dy / 2, source_dx, source_dy),
        src_crs=fraction.crs.attrs['crs_wkt'],
        src_nodata=np.nan,
        dst_transform=from_origin(x[0] - dx / 2, y[0] + dy / 2, dx, dy),
        dst_crs=epsg,
        dst_nodata=np.nan,
        resampling=Resampling.average,
    )
    return xr.DataArray(on_grid, dims=('y', 'x'), coords={'y': y, 'x': x}, attrs={'units': '1'})
