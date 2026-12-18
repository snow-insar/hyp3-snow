"""HyP3 process for the uncorrected SWE change retrieval from one NISAR GUNW."""
import argparse
import logging
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import xarray as xr
from hyp3lib.aws import S3_CLIENT, upload_file_to_s3

from hyp3_snow.constants import NISAR_REPEAT_DAYS
from hyp3_snow.fsca import zero_snow_free
from hyp3_snow.gunw_corrections import remove_ionosphere, remove_troposphere
from hyp3_snow.io.dem import dem_on_grid, get_dem_for_gunw
from hyp3_snow.io.geotiff import read_geotiff, write_geotiff
from hyp3_snow.io.gunw import (
    download_gunw,
    get_datetimes,
    get_footprint,
    get_track_frame,
    get_wavelength,
    read_gunw,
)
from hyp3_snow.io.snotel import search_snotel
from hyp3_snow.lia import local_incidence_angle
from hyp3_snow.phase_referencing import reference_using_all_snotels
from hyp3_snow.phase_to_swe import phase_to_swe_change

log = logging.getLogger(__name__)


def retrieve_nearest_neighbor_swe_change(gunw_path, dem_path, spires_dir):
    """SWE change [meters] over the pair of one NISAR GUNW, on the GUNW's (y, x) grid with its EPSG code in attrs.

    The GUNW's phase has its ionosphere and troposphere screens removed, is referenced to the SNOTEL stations in
    its footprint, converted to SWE change (Leinss et al. 2015) and set to 0 where SPIReS, downloaded to `spires_dir`,
    sees no snow on both dates. NaN where there is no phase or the GUNW marks a pixel as not valid or as water.
    """
    # Read the GUNW, with phase only on land where both acquisitions are valid: its layers, grid, wavelength,
    # footprint and the two overpass times (UTC)
    gunw = read_gunw(gunw_path, valid_only=True, water_mask=True)
    x, y, epsg = gunw.x.values, gunw.y.values, gunw.attrs["epsg"]
    wavelength = get_wavelength(gunw_path)
    footprint = get_footprint(gunw_path)
    times = get_datetimes(gunw_path)

    # Terrain on the phase grid, then the phase with the GUNW's own atmosphere screens taken out
    elevation = dem_on_grid(dem_path, x, y, epsg)
    incidence_angle = local_incidence_angle(elevation, gunw)
    phase = remove_ionosphere(gunw.unwrapped_phase, gunw)
    phase = remove_troposphere(phase, gunw, elevation)

    # SNOTEL stations in the footprint; without one there is nothing to reference the phase to
    stations = search_snotel(footprint)
    if stations.empty:
        raise ValueError("No SNOTEL station in the GUNW footprint to reference the phase to")

    # Shift the whole phase so that, at the stations, it agrees with the phase their SWE changes predict
    phase = reference_using_all_snotels(phase, incidence_angle, stations, times, wavelength, epsg)

    # Phase to SWE change, with no change where SPIReS sees no snow on both dates
    swe_change = phase_to_swe_change(phase, incidence_angle, wavelength)
    swe_change = zero_snow_free(swe_change, epsg, footprint, times, spires_dir)
    return swe_change.assign_attrs(epsg=epsg)


def retrieve_cumulative_swe_from_change(swe_changes):
    """SWE [meters] built up over consecutive pairs, from their SWE changes on one (y, x) grid, given in date order.

    The sum restarts from 0 wherever a pair is snow free, which its exact 0 marks, and is NaN from a pair without
    phase until the next such restart.
    """
    swe = xr.zeros_like(swe_changes[-1])
    for swe_change in swe_changes:
        if not (np.array_equal(swe_change.x, swe.x) and np.array_equal(swe_change.y, swe.y)):
            raise ValueError("The SWE changes are not all on one grid")
        swe = (swe + swe_change.values).where(swe_change.values != 0, 0)
    return swe


def main():
    """Entry point of the retrieval (++process nearest_neighbor_swe_retrieval).

    Writes {track}_{frame}_{date1}_{date2}_swe_change.tif and, when the pairs run from the start of the water year
    to this one without a gap, {track}_{frame}_{date2}_swe.tif. The bucket keeps, under
    {bucket-root}/{track}/{frame}, every SWE change and SWE file of the frame, so that each new pair finds the pairs
    before it. The products of this job also go under --bucket-prefix, as for any HyP3 job. Without a bucket, the
    working folder plays the first part.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("granule", help="Name of the NISAR GUNW granule at ASF")
    parser.add_argument("--bucket", help="AWS S3 bucket HyP3 uploads the products of this job to")
    parser.add_argument("--bucket-prefix", default="", help="Prefix of the products in --bucket")
    parser.add_argument("--bucket-root", default="nearest_neighbor_swe_retrieval", help="Prefix of the track folders in --bucket")
    args = parser.parse_args()

    # Download the GUNW from ASF into the working folder
    work_dir = Path.cwd()
    gunw_path = download_gunw(args.granule, work_dir)
    track, frame = get_track_frame(gunw_path)
    date1, date2 = (time.date() for time in get_datetimes(gunw_path))
    name = f"{track:03d}_{frame:03d}"
    frame_prefix = f"{args.bucket_root}/{track:03d}/{frame:03d}"

    # Bring the frame's SWE change files from the bucket into the working folder (one listing holds 1000 files)
    if args.bucket:
        listing = S3_CLIENT.list_objects_v2(Bucket=args.bucket, Prefix=f"{frame_prefix}/")
        for key in [item["Key"] for item in listing.get("Contents", [])]:
            if key.endswith("_swe_change.tif"):
                S3_CLIENT.download_file(args.bucket, key, str(work_dir / Path(key).name))

    # The NISAR DEM over the GUNW
    dem_path = get_dem_for_gunw(gunw_path, work_dir / "dem.tif")

    # SWE change of this pair, written with its two dates as tags
    swe_change = retrieve_nearest_neighbor_swe_change(gunw_path, dem_path, work_dir / "spires")
    epsg = swe_change.attrs["epsg"]
    tags = {"start_date": date1.isoformat(), "end_date": date2.isoformat()}
    out_path = work_dir / f"{name}_{date1:%Y%m%d}_{date2:%Y%m%d}_swe_change.tif"
    product_paths = [write_geotiff(swe_change, epsg, out_path, tags)]

    # The water year of this pair starts on the 1 October before its second date
    water_year_start = date(date2.year if date2.month >= 10 else date2.year - 1, 10, 1)

    # Past pairs of this water year, by the dates in their tags: those ending after the water year starts and no
    # later than this pair starts
    past = []
    for path in work_dir.glob(f"{name}_*_swe_change.tif"):
        past_change = read_geotiff(path)
        start, end = date.fromisoformat(past_change.attrs["start_date"]), date.fromisoformat(past_change.attrs["end_date"])
        if water_year_start < end <= date1:
            past.append((start, end, past_change))
    past.sort(key=lambda pair: pair[0])

    # The cumulative SWE needs every pair of the water year up to this one. NISAR rarely passes over on 1 October, so
    # the first pair must either span it or start at the first pass after it, which is less than one repeat later
    first_pass_limit = water_year_start + timedelta(days=NISAR_REPEAT_DAYS)
    # Each past pair must end on the date the next one starts
    pairs = [(start, end) for start, end, past_change in past] + [(date1, date2)]
    ends = [end for start, end in pairs[:-1]]
    next_starts = [start for start, end in pairs[1:]]
    if pairs[0][0] < first_pass_limit and ends == next_starts:
        swe = retrieve_cumulative_swe_from_change([past_change for start, end, past_change in past] + [swe_change])
        tags = {"start_date": pairs[0][0].isoformat(), "end_date": date2.isoformat()}
        product_paths.append(write_geotiff(swe, epsg, work_dir / f"{name}_{date2:%Y%m%d}_swe.tif", tags))
    else:
        log.warning("No cumulative SWE: the pairs do not run from %s to %s without a gap", water_year_start, date2)

    # Put the files in the frame's folder and in this job's folder
    if args.bucket:
        for path in product_paths:
            upload_file_to_s3(path, args.bucket, frame_prefix)
            upload_file_to_s3(path, args.bucket, args.bucket_prefix)
