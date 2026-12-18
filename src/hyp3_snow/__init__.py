"""Snow retrievals for HyP3.

  __main__.py                          HyP3 entry point: hands over to the process named by ++process
  nearest_neighbor_swe_retrieval/      SWE change and cumulative SWE from NISAR GUNWs
  io/                                  reading, writing and downloading data
  etc/                                 entry point script of the Docker image

  constants.py           physical constants, product paths, URLs and settings
  lia.py                 local incidence angle from a DEM and the GUNW look vectors
  gunw_corrections.py    removing the GUNW's ionosphere and troposphere phase screens
  phase_referencing.py   referencing phase to SNOTEL stations
  phase_to_swe.py        phase to SWE change and back (Leinss et al. 2015)
  fsca.py                setting snow-free pixels to 0 with SPIReS
"""
