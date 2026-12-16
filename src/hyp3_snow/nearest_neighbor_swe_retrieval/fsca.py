"""Use SPIReS snow cover to set the snow-free pixels of a SWE or SWE change grid to 0."""
import numpy as np

from hyp3_snow.io.fsca import download_fsca, fsca_on_grid, read_fsca


def zero_snow_free(data, epsg, footprint, times, spires_dir):
    """Set `data` (y, x) to 0 where SPIReS sees no snow at every one of `times`; any snow at one of them keeps a pixel.

    `footprint` is the area in longitude and latitude to get SPIReS for, downloaded to `spires_dir`.
    """
    # Snow fraction on the grid of the data at each time
    snow_fractions = []
    for time in times:
        paths = download_fsca(footprint, f"{time:%Y-%m-%d}", spires_dir)
        snow_fractions.append(fsca_on_grid(read_fsca(paths), data.x.values, data.y.values, epsg))

    # A pixel is snow free when its largest snow fraction over the times is 0
    return data.where(np.max(snow_fractions, axis=0) != 0, 0)
