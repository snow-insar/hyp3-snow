"""Setting snow-free pixels to 0 with SPIReS."""
import numpy as np

import conftest as synthetic
from hyp3_snow.nearest_neighbor_swe_retrieval.fsca import zero_snow_free

TIMES = (synthetic.overpass("2026-01-14"), synthetic.overpass("2026-02-07"))


def snow(**pixels):
    """Snow fraction grid of ones with the given values at the first pixels of the top row."""
    fraction = np.ones((20, 24), dtype="float32")
    fraction[0, : len(pixels["top_row"])] = pixels["top_row"]
    return fraction


def test_zero_only_where_no_snow_at_every_time(swe_grid, fake_fsca):
    # Top row pixels: no snow at both times, no snow at the first only, at the second only, partial snow at both
    fake_fsca["2026-01-14"] = snow(top_row=[0, 0, 0.4, 0.1])
    fake_fsca["2026-02-07"] = snow(top_row=[0, 0.3, 0, 0.1])
    result = zero_snow_free(swe_grid(0.05), synthetic.EPSG, None, TIMES, "spires")
    np.testing.assert_allclose(result.values[0, :4], [0, 0.05, 0.05, 0.05])
    np.testing.assert_allclose(result.values[1:], 0.05)


def test_snow_free_pixel_with_no_data_becomes_zero(swe_grid, fake_fsca):
    fake_fsca["2026-01-14"] = fake_fsca["2026-02-07"] = snow(top_row=[0])
    data = swe_grid(0.05)
    data[0, 0] = data[5, 5] = np.nan
    result = zero_snow_free(data, synthetic.EPSG, None, TIMES, "spires")
    assert result.values[0, 0] == 0
    assert np.isnan(result.values[5, 5])


def test_pixel_with_no_snow_cover_value_is_kept(swe_grid, fake_fsca):
    fake_fsca["2026-01-14"] = snow(top_row=[np.nan, np.nan])
    fake_fsca["2026-02-07"] = snow(top_row=[np.nan, 0])
    result = zero_snow_free(swe_grid(0.05), synthetic.EPSG, None, TIMES, "spires")
    np.testing.assert_allclose(result.values[0, :2], 0.05)


def test_asks_for_snow_cover_on_the_two_dates(monkeypatch, swe_grid, fake_fsca):
    asked = []
    module = "hyp3_snow.nearest_neighbor_swe_retrieval.fsca"
    monkeypatch.setattr(f"{module}.download_fsca", lambda footprint, date, spires_dir: asked.append(date) or date)
    zero_snow_free(swe_grid(0.05), synthetic.EPSG, None, TIMES, "spires")
    assert asked == ["2026-01-14", "2026-02-07"]
