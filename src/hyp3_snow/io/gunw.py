"""Read the layers of a NISAR GUNW that the snow retrieval needs."""

import logging
from datetime import datetime, timezone
from pathlib import Path

import asf_search
import h5py
import numpy as np
import shapely
import xarray as xr

from hyp3_snow.constants import GRIDS_GROUP, IDENTIFICATION_GROUP, RADAR_GRID_GROUP, SPEED_OF_LIGHT
from hyp3_snow.io.fetch import retry

log = logging.getLogger(__name__)


def read_gunw(gunw_path, frequency='frequencyA', polarization='HH', valid_only=False, water_mask=False):
    """Read unwrapped phase, coherence, phase screens and line-of-sight vectors from a NISAR GUNW.

    Phase [radians], coherence and the ionosphere screen [radians] sit on the product's ('y', 'x') grid. The
    line-of-sight unit vectors (ground to sensor: east, north, up) and the hydrostatic and wet troposphere screens
    [radians] sit on the coarse radar grid ('radar_height', 'radar_y', 'radar_x'), with heights in meters above the
    WGS84 ellipsoid. All x and y are meters in the product's UTM zone, whose EPSG is in attrs.

    With `valid_only`, phase, coherence and the ionosphere screen are NaN wherever the product's validDataMask does not
    mark both the reference and the secondary as valid, which it defines as fully focused data. With `water_mask`,
    they are NaN wherever the product's mask flags water.

    validDataMask came with processor P05036 (product version 1.0.20). An older GUNW, such as one from P05023, does not
    have it, so `valid_only` falls back to the subswath digits of the product's mask: valid where both the reference
    and the secondary subswath numbers are nonzero. On a P05036 GUNW (track 120 frame 21, 2026-12-07 to 12-19) that
    marked valid 9,139,626 of the 9,140,330 pixels validDataMask marks valid, and no pixel it marks invalid.

    A GUNW has no layover or shadow mask (checked on processors P05023 and P05036: the processing ran with
    write_layover_shadow off), so there is no option for one here. Those two masks are to be made separately for
    each frame.
    """
    with h5py.File(gunw_path, 'r') as gunw_file:
        # Phase and coherence on the geocoded grid
        layer = gunw_file[f'{GRIDS_GROUP}/{frequency}/unwrappedInterferogram/{polarization}']
        coords = {'y': layer['yCoordinates'][:], 'x': layer['xCoordinates'][:]}
        unwrapped_phase = xr.DataArray(layer['unwrappedPhase'][:], dims=('y', 'x'), coords=coords)
        coherence = xr.DataArray(layer['coherenceMagnitude'][:], dims=('y', 'x'), coords=coords)
        ionosphere = xr.DataArray(layer['ionospherePhaseScreen'][:], dims=('y', 'x'), coords=coords)
        epsg = int(layer['projection'][()])

        if valid_only:
            if 'validDataMask' in layer:
                # validDataMask is 3 where both acquisitions are valid: bit 1 for the reference, bit 0 for the secondary
                valid = layer['validDataMask'][:] == 3
            else:
                # Older GUNWs: the tens and ones digits of mask's lowest byte are the reference and secondary
                # subswath numbers, 0 for an invalid sample; 255 is the fill value
                log.info('%s has no validDataMask; using the subswath digits of mask instead', Path(gunw_path).name)
                low = gunw_file[f'{GRIDS_GROUP}/{frequency}/unwrappedInterferogram/mask'][:] & 0xFF
                valid = (low != 255) & ((low // 10) % 10 > 0) & (low % 10 > 0)
            unwrapped_phase, coherence, ionosphere = (data.where(valid) for data in (unwrapped_phase, coherence, ionosphere))

        # The lowest byte of mask is a three digit number whose hundreds digit is 1 on water
        if water_mask:
            mask = gunw_file[f'{GRIDS_GROUP}/{frequency}/unwrappedInterferogram/mask'][:]
            land = (mask & 0xFF) // 100 != 1
            unwrapped_phase, coherence, ionosphere = (data.where(land) for data in (unwrapped_phase, coherence, ionosphere))

        # Line-of-sight vectors and troposphere screens on the radar grid cube
        radar_grid = gunw_file[RADAR_GRID_GROUP]
        radar_dims = ('radar_height', 'radar_y', 'radar_x')
        radar_coords = {
            'radar_height': radar_grid['heightAboveEllipsoid'][:],
            'radar_y': radar_grid['yCoordinates'][:],
            'radar_x': radar_grid['xCoordinates'][:],
        }
        los_east = xr.DataArray(radar_grid['losUnitVectorX'][:], dims=radar_dims, coords=radar_coords)
        los_north = xr.DataArray(radar_grid['losUnitVectorY'][:], dims=radar_dims, coords=radar_coords)
        hydrostatic = radar_grid['hydrostaticTroposphericPhaseScreen'][:].astype('float32')
        wet = radar_grid['wetTroposphericPhaseScreen'][:].astype('float32')
        troposphere_hydrostatic = xr.DataArray(hydrostatic, dims=radar_dims, coords=radar_coords)
        troposphere_wet = xr.DataArray(wet, dims=radar_dims, coords=radar_coords)
        if int(radar_grid['projection'][()]) != epsg:
            raise ValueError('The radar grid and the phase grid of the GUNW are in different projections')

    # The product stores only east and north; up is what is left of the unit vector
    los_up = np.sqrt(1 - los_east**2 - los_north**2)

    for screen in (unwrapped_phase, ionosphere, troposphere_hydrostatic, troposphere_wet):
        screen.attrs['units'] = 'rad'
    coherence.attrs['units'] = '1'
    return xr.Dataset(
        {
            'unwrapped_phase': unwrapped_phase,
            'coherence': coherence,
            'ionosphere': ionosphere,
            'troposphere_hydrostatic': troposphere_hydrostatic,
            'troposphere_wet': troposphere_wet,
            'los_east': los_east,
            'los_north': los_north,
            'los_up': los_up,
        },
        attrs={'epsg': epsg},
    )


def get_wavelength(gunw_path, frequency='frequencyA'):
    """Radar wavelength [meters] of a NISAR GUNW, from its center frequency."""
    with h5py.File(gunw_path, 'r') as gunw_file:
        center_frequency = float(gunw_file[f'{GRIDS_GROUP}/{frequency}/centerFrequency'][()])
    wavelength = SPEED_OF_LIGHT / center_frequency
    if not 0.2 < wavelength < 0.3:
        raise ValueError(f'GUNW wavelength {wavelength} m is not L-band')
    return wavelength


def get_datetimes(gunw_path):
    """Reference and secondary acquisition start times of a NISAR GUNW, as UTC datetimes."""
    with h5py.File(gunw_path, 'r') as gunw_file:
        identification = gunw_file[IDENTIFICATION_GROUP]
        # The product writes UTC times with no time zone suffix
        reference, secondary = (
            datetime.fromisoformat(identification[f'{role}ZeroDopplerStartTime'][()].decode()).replace(tzinfo=timezone.utc)
            for role in ('reference', 'secondary')
        )
    return reference, secondary


def get_track_frame(gunw_path):
    """Track and frame numbers of a NISAR GUNW."""
    with h5py.File(gunw_path, 'r') as gunw_file:
        identification = gunw_file[IDENTIFICATION_GROUP]
        return int(identification['trackNumber'][()]), int(identification['frameNumber'][()])


def get_epsg(gunw_path, frequency='frequencyA', polarization='HH'):
    """EPSG code of the UTM zone a NISAR GUNW's unwrapped phase is gridded in."""
    with h5py.File(gunw_path, 'r') as gunw_file:
        return int(gunw_file[f'{GRIDS_GROUP}/{frequency}/unwrappedInterferogram/{polarization}/projection'][()])


def get_footprint(gunw_path):
    """Footprint of a NISAR GUNW as a shapely polygon in longitude and latitude."""
    with h5py.File(gunw_path, 'r') as gunw_file:
        return shapely.from_wkt(gunw_file[IDENTIFICATION_GROUP]['boundingPolygon'][()].decode())


def download_gunw(granule, out_dir):
    """Download a NISAR GUNW from ASF by granule name into `out_dir` and return the path of its HDF5 file.

    Needs Earthdata Login credentials for urs.earthdata.nasa.gov in ~/.netrc.
    """
    # The granule also has a QA statistics HDF5 file; keep only the product itself
    urls = [url for url in retry(asf_search.granule_search, granule).find_urls() if url.endswith(f'/{granule}.h5')]
    if len(urls) != 1:
        raise ValueError(f'Expected one HDF5 file at ASF for {granule}, found {len(urls)}')
    retry(asf_search.download_url, url=urls[0], path=str(out_dir))
    return Path(out_dir) / urls[0].split('/')[-1]
