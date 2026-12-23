# hyp3-snow

A [HyP3](https://hyp3-docs.asf.alaska.edu/) plugin that estimates snow water equivalent (SWE) from NISAR interferograms. This code is under development.

## What it does

For one NISAR GUNW it:

1. Removes the ionosphere and troposphere phase that come with the product.
2. Shifts the full-scene phase to agree with the SWE change at the SNOTEL stations in the frame.
3. Converts phase to SWE change (Leinss et al., 2015).
4. Sets the change to 0 where SPIReS snow cover reads 0 on both dates.
5. Calculates the cumulative SWE, if SWE changes are available from the start of the water year (October 1). The first pair can span October 1 or start at the first NISAR pass after it, up to 12 days later.

## Running it

Needs a NASA Earthdata login in `~/.netrc` or in `EARTHDATA_USERNAME` and `EARTHDATA_PASSWORD`.

```bash
python -m pip install .
```

```bash
python -m hyp3_snow ++process nearest_neighbor_swe_retrieval <GUNW granule name>
```

## Outputs

GeoTIFFs in meters of SWE, written to the current folder:

- `{track}_{frame}_{date1}_{date2}_swe_change.tif`: SWE change over the pair
- `{track}_{frame}_{date2}_swe.tif`: SWE summed over the water year, written when every earlier pair of the frame is present

## Limitations

- A frame needs at least one SNOTEL station.
- GUNWs from before processor P05036 (acquired before mid-October 2026) have no validDataMask; their valid pixels come from the subswath digits of the product's mask instead.
- The conversion holds for dry snow only.
- Layover and shadow are not masked.

## Contributing

This repository is published automatically from a development repository. Please open an issue for bugs and questions.

## Reference

Leinss, S., Wiesmann, A., Lemmetyinen, J., and Hajnsek, I. (2015). Snow water equivalent of dry snow measured by differential interferometry. IEEE JSTARS, 8(8), 3773-3790. https://doi.org/10.1109/JSTARS.2015.2432031
