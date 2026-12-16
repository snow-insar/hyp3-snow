"""Read and write retrieval rasters as GeoTIFFs."""

from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from rasterio.transform import from_origin


def write_geotiff(data, epsg, out_path, tags=None):
    """Write a ('y', 'x') DataArray with pixel-center coordinates [meters] as a float32 cloud-optimized GeoTIFF.

    Missing values are NaN. `tags` is a dict of text to store in the file, such as its dates. Returns the path.
    """
    x, y = data.x.values, data.y.values
    dx, dy = x[1] - x[0], y[0] - y[1]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        'driver': 'COG',
        'dtype': 'float32',
        'count': 1,
        'height': len(y),
        'width': len(x),
        'crs': epsg,
        'transform': from_origin(x[0] - dx / 2, y[0] + dy / 2, dx, dy),
        'nodata': np.nan,
        'compress': 'deflate',
    }
    with rasterio.open(out_path, 'w', **profile) as out_file:
        out_file.write(data.values.astype('float32'), 1)
        out_file.update_tags(**(tags or {}))
    return out_path


def read_geotiff(path):
    """Read the first band of a GeoTIFF as a float32 ('y', 'x') DataArray with pixel-center coordinates.

    Nodata pixels are NaN. The file's tags and the projection's EPSG code are in attrs.
    """
    with rasterio.open(path) as tif:
        data = tif.read(1, masked=True).astype('float32').filled(np.nan)
        # Pixel centers of each column and row
        x, _ = tif.xy(np.zeros(tif.width), np.arange(tif.width))
        _, y = tif.xy(np.arange(tif.height), np.zeros(tif.height))
        attrs = tif.tags() | {'epsg': tif.crs.to_epsg()}
    return xr.DataArray(data, dims=('y', 'x'), coords={'y': np.asarray(y), 'x': np.asarray(x)}, attrs=attrs)
