"""Constants shared across hyp3_snow."""

# Physical constants and unit conversions
SPEED_OF_LIGHT = 299_792_458.0  # meters per second
METERS_PER_INCH = 0.0254
METERS_PER_FOOT = 0.3048

# Groups inside a NISAR GUNW HDF5 file
GRIDS_GROUP = 'science/LSAR/GUNW/grids'
RADAR_GRID_GROUP = 'science/LSAR/GUNW/metadata/radarGrid'
IDENTIFICATION_GROUP = 'science/LSAR/identification'

# NISAR passes over a frame every this many days
NISAR_REPEAT_DAYS = 12

# NISAR DEM v1.2 mosaic at ASF: Copernicus-derived, heights in meters above the WGS84 ellipsoid
NISAR_DEM_URL = 'https://nisar.asf.earthdatacloud.nasa.gov/NISAR/DEM/v1.2/EPSG4326/EPSG4326.vrt'
# How the DEM is resampled onto the phase grid: the name of a rasterio Resampling method
DEM_RESAMPLING = 'bilinear'

# NRCS AWDB web service, the source of SNOTEL data
AWDB_URL = 'https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1'
# Network requests are tried this many times, this many seconds apart
FETCH_TRIES = 3
FETCH_WAIT = 10
# A station reading counts for an overpass only if it is within this many hours of it
SNOTEL_TIME_TOLERANCE = 3

# SPIReS snow cover at NSIDC Snow Today
SPIRES_URL = 'ftp://dtn.rc.colorado.edu/shares/snow-today/gridded_data'
# MODIS sinusoidal grid: sphere radius and the width of one tile, both in meters
SPHERE_RADIUS = 6371007.181
TILE_SIZE = 1111950.5197
