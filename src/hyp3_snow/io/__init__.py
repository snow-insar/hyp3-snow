"""Reading, writing and downloading the data the retrievals use.

  gunw.py       NISAR GUNW: download from ASF, layers, wavelength, dates, track and frame, footprint
  dem.py        NISAR DEM: fetch over an area or a GUNW, regrid onto a grid
  snotel.py     SNOTEL stations: search inside a geometry, hourly SWE and snow depth
  fsca.py       SPIReS snow fraction: download, read, regrid onto a grid
  geotiff.py    cloud-optimized GeoTIFFs with tags, as arrays with pixel-center coordinates
  fetch.py      network requests with retries
"""
