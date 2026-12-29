"""The Leinss conversion, the two retrieval functions and the files main() writes."""
import logging
import shutil
import sys
import zipfile

import numpy as np
import pytest
from rasterio.warp import transform_bounds

import conftest as synthetic
from hyp3_snow.io.geotiff import read_geotiff
from hyp3_snow.nearest_neighbor_swe_retrieval import process
from hyp3_snow.phase_to_swe import phase_to_swe_change, swe_change_to_phase

# A box in longitude and latitude around columns 5 to 14 and rows 4 to 11 of the synthetic grid, with the station in it
BOUNDS = list(
    transform_bounds(synthetic.EPSG, 4326, synthetic.X[5], synthetic.Y[11], synthetic.X[14], synthetic.Y[4])
)


def test_phase_to_swe_change_value():
    # Leinss et al. (2015), Eq. 18, by hand at 0.7 rad incidence
    expected = 2.0 * 0.24 / (2 * np.pi * (1.59 + 0.7**2.5))
    assert phase_to_swe_change(2.0, 0.7, 0.24) == pytest.approx(expected)
    assert phase_to_swe_change(2.0, 0.7, 0.24, alpha=0.5) == pytest.approx(2 * expected)


def test_positive_phase_is_a_swe_increase():
    assert phase_to_swe_change(1.0, 0.6, 0.24) > 0 > phase_to_swe_change(-1.0, 0.6, 0.24)


def test_swe_change_to_phase_is_the_inverse():
    phase = np.linspace(-20, 20, 9)
    for alpha in (1.0, 0.8):
        swe_change = phase_to_swe_change(phase, 0.6, 0.24, alpha)
        np.testing.assert_allclose(swe_change_to_phase(swe_change, 0.6, 0.24, alpha), phase)


def test_swe_change_recovers_the_synthetic_field(make_gunw, dem_path, fake_snotel, fake_fsca):
    swe_change = process.retrieve_nearest_neighbor_swe_change(make_gunw("2026-01-14", "2026-02-07"), dem_path, "spires")
    assert swe_change.dims == ("y", "x") and swe_change.attrs["epsg"] == synthetic.EPSG
    np.testing.assert_allclose(swe_change, synthetic.true_swe_change("2026-01-14", "2026-02-07"), atol=1e-5)


def test_swe_change_is_zero_where_snow_free(make_gunw, dem_path, fake_snotel, fake_fsca):
    snow_fraction = np.ones((20, 24), dtype="float32")
    snow_fraction[:5, :5] = 0
    fake_fsca["2026-01-14"] = fake_fsca["2026-02-07"] = snow_fraction
    swe_change = process.retrieve_nearest_neighbor_swe_change(make_gunw("2026-01-14", "2026-02-07"), dem_path, "spires")
    assert (swe_change.values[:5, :5] == 0).all()
    expected = synthetic.true_swe_change("2026-01-14", "2026-02-07")
    np.testing.assert_allclose(swe_change.values[5:, 5:], expected[5:, 5:], atol=1e-5)


def test_swe_change_is_nan_where_the_gunw_is_not_valid(make_gunw, dem_path, fake_snotel, fake_fsca):
    import h5py

    from hyp3_snow.constants import GRIDS_GROUP

    path = make_gunw("2026-01-14", "2026-02-07")
    with h5py.File(path, "a") as gunw_file:
        gunw_file[f"{GRIDS_GROUP}/frequencyA/unwrappedInterferogram/HH/validDataMask"][15:, 15:] = 1
    swe_change = process.retrieve_nearest_neighbor_swe_change(path, dem_path, "spires")
    assert np.isnan(swe_change.values[15:, 15:]).all()
    expected = synthetic.true_swe_change("2026-01-14", "2026-02-07")
    np.testing.assert_allclose(swe_change.values[:15], expected[:15], atol=1e-5)


def test_swe_change_with_bounds_is_cut_to_the_box(make_gunw, dem_path, fake_snotel, fake_fsca):
    swe_change = process.retrieve_nearest_neighbor_swe_change(
        make_gunw("2026-01-14", "2026-02-07"), dem_path, "spires", bounds=BOUNDS
    )
    np.testing.assert_array_equal(swe_change.x, synthetic.X[5:15])
    np.testing.assert_array_equal(swe_change.y, synthetic.Y[4:12])
    expected = synthetic.true_swe_change("2026-01-14", "2026-02-07")[4:12, 5:15]
    np.testing.assert_allclose(swe_change, expected, atol=1e-5)


def test_swe_change_with_bounds_off_the_gunw_fails(make_gunw, dem_path, fake_snotel, fake_fsca):
    with pytest.raises(ValueError, match="do not overlap the GUNW"):
        process.retrieve_nearest_neighbor_swe_change(
            make_gunw("2026-01-14", "2026-02-07"), dem_path, "spires", bounds=[10.0, 10.0, 10.1, 10.1]
        )


def test_swe_change_needs_a_station(monkeypatch, make_gunw, dem_path, fake_snotel, fake_fsca, station):
    monkeypatch.setattr("hyp3_snow.nisar_swe.search_snotel", lambda footprint: station.iloc[:0])
    with pytest.raises(ValueError, match="No SNOTEL station in the GUNW footprint"):
        process.retrieve_nearest_neighbor_swe_change(make_gunw("2026-01-14", "2026-02-07"), dem_path, "spires")


def test_cumulative_swe_adds_the_pairs(swe_grid):
    swe = process.retrieve_cumulative_swe_from_change([swe_grid(0.02), swe_grid(-0.005), swe_grid(0.01)])
    np.testing.assert_allclose(swe, 0.025)


def test_cumulative_swe_of_one_pair_is_that_pair(swe_grid):
    pair = swe_grid(np.random.default_rng(1).normal(size=(20, 24)))
    np.testing.assert_array_equal(process.retrieve_cumulative_swe_from_change([pair]), pair)


def test_cumulative_swe_restarts_from_zero_where_a_pair_is_snow_free(swe_grid):
    # At the first pixel the middle pair is snow free, which its exact 0 marks
    middle = swe_grid(0.01)
    middle[0, 0] = 0
    swe = process.retrieve_cumulative_swe_from_change([swe_grid(0.02), middle, swe_grid(0.03)])
    assert swe.values[0, 0] == pytest.approx(0.03)
    np.testing.assert_allclose(swe.values[1:], 0.06)


def test_cumulative_swe_is_nan_after_a_pair_without_phase_until_a_restart(swe_grid):
    first, second, third = swe_grid(0.02), swe_grid(0.01), swe_grid(0.03)
    first[0, 0] = first[0, 1] = np.nan
    second[0, 1] = 0
    swe = process.retrieve_cumulative_swe_from_change([first, second, third])
    assert np.isnan(swe.values[0, 0])
    assert swe.values[0, 1] == pytest.approx(0.03)


def test_cumulative_swe_rejects_pairs_on_different_grids(swe_grid):
    shifted = swe_grid(0.01).assign_coords(x=synthetic.X + 80)
    with pytest.raises(ValueError, match="not all on one grid"):
        process.retrieve_cumulative_swe_from_change([shifted, swe_grid(0.01)])


@pytest.fixture
def run_main(monkeypatch, tmp_path, make_gunw, dem_path, fake_snotel, fake_fsca):
    """Run main() for a pair of dates in an empty working folder that already holds the DEM, with no bucket."""
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    shutil.copy(dem_path, work_dir / "dem.tif")
    monkeypatch.chdir(work_dir)
    monkeypatch.setattr(process, "download_gunw", lambda granule, out_dir: granule)

    def run(start, end, *arguments):
        monkeypatch.setattr(sys, "argv", ["nearest_neighbor_swe_retrieval", str(make_gunw(start, end)), *arguments])
        process.main()
        return sorted(path.name for path in work_dir.glob("077_024_*.tif"))

    return run


def test_main_writes_the_first_pair_and_its_cumulative_swe(run_main):
    assert run_main("2025-09-27", "2026-01-14") == ["077_024_20250927_20260114_swe_change.tif", "077_024_20260114_swe.tif"]
    swe_change, swe = read_geotiff("077_024_20250927_20260114_swe_change.tif"), read_geotiff("077_024_20260114_swe.tif")
    np.testing.assert_allclose(swe_change, synthetic.true_swe_change("2025-09-27", "2026-01-14"), atol=1e-5)
    np.testing.assert_array_equal(swe, swe_change)
    for product in (swe_change, swe):
        assert (product.attrs["start_date"], product.attrs["end_date"]) == ("2025-09-27", "2026-01-14")


def test_main_adds_consecutive_pairs(run_main):
    run_main("2025-09-27", "2026-01-14")
    names = run_main("2026-01-14", "2026-02-07")
    assert "077_024_20260114_20260207_swe_change.tif" in names and "077_024_20260207_swe.tif" in names
    swe = read_geotiff("077_024_20260207_swe.tif")
    np.testing.assert_allclose(swe, synthetic.true_swe_change("2025-09-27", "2026-02-07"), atol=2e-5)
    assert (swe.attrs["start_date"], swe.attrs["end_date"]) == ("2025-09-27", "2026-02-07")


def test_main_rerun_of_a_pair_does_not_change_the_chain(run_main):
    run_main("2025-09-27", "2026-01-14")
    run_main("2026-01-14", "2026-02-07")
    before = read_geotiff("077_024_20260207_swe.tif")
    run_main("2025-09-27", "2026-01-14")
    run_main("2026-01-14", "2026-02-07")
    np.testing.assert_array_equal(read_geotiff("077_024_20260207_swe.tif"), before)


def test_main_writes_no_cumulative_swe_after_a_gap(run_main, caplog):
    run_main("2025-09-27", "2026-01-14")
    with caplog.at_level(logging.WARNING):
        names = run_main("2026-01-26", "2026-02-07")
    assert "077_024_20260126_20260207_swe_change.tif" in names
    assert "077_024_20260207_swe.tif" not in names
    assert "without a gap" in caplog.text


def test_main_writes_no_cumulative_swe_when_the_pairs_start_a_repeat_after_october_1(run_main, caplog):
    with caplog.at_level(logging.WARNING):
        run_main("2025-10-13", "2026-01-14")
        names = run_main("2026-01-14", "2026-02-07")
    assert names == ["077_024_20251013_20260114_swe_change.tif", "077_024_20260114_20260207_swe_change.tif"]
    assert "2025-10-01" in caplog.text


@pytest.mark.parametrize("start", ["2025-10-01", "2025-10-12"])
def test_main_writes_the_cumulative_swe_from_the_first_pass_of_the_water_year(run_main, start):
    assert "077_024_20260114_swe.tif" in run_main(start, "2026-01-14")


def test_main_leaves_out_pairs_of_an_earlier_water_year(run_main):
    run_main("2025-09-06", "2025-09-18")
    names = run_main("2025-09-27", "2026-01-14")
    assert "077_024_20260114_swe.tif" in names
    np.testing.assert_array_equal(
        read_geotiff("077_024_20260114_swe.tif"), read_geotiff("077_024_20250927_20260114_swe_change.tif")
    )


def test_main_with_bounds_keeps_its_own_chain(run_main):
    # HyP3 passes the box as one space-separated string
    box = " ".join(str(value) for value in BOUNDS)
    subset = "_subset_" + "_".join(f"{value:g}" for value in BOUNDS)
    run_main("2025-09-27", "2026-01-14")
    run_main("2025-09-27", "2026-01-14", "--bounds", box)
    names = run_main("2026-01-14", "2026-02-07", "--bounds", box)
    assert f"077_024_20260114_20260207{subset}_swe_change.tif" in names and f"077_024_20260207{subset}_swe.tif" in names
    # The whole frame has no second pair, so it has no cumulative SWE on the second date
    assert "077_024_20260207_swe.tif" not in names
    swe = read_geotiff(f"077_024_20260207{subset}_swe.tif")
    np.testing.assert_allclose(swe, synthetic.true_swe_change("2025-09-27", "2026-02-07")[4:12, 5:15], atol=2e-5)


def test_main_without_bounds_from_hyp3_runs_the_whole_frame(run_main):
    assert "077_024_20250927_20260114_swe_change.tif" in run_main("2025-09-27", "2026-01-14", "--bounds", "None")


def test_main_rejects_bounds_without_four_coordinates(run_main):
    with pytest.raises(ValueError, match="four coordinates"):
        run_main("2025-09-27", "2026-01-14", "--bounds", "1 2 3")


def test_main_tags_only_the_job_copy_as_a_product(monkeypatch, run_main):
    # Stand-ins for S3: an empty frame folder, and lists of what is uploaded plainly and through hyp3lib, which tags
    plain, tagged = [], []

    class Client:
        def list_objects_v2(self, Bucket, Prefix):
            return {}

        def upload_file(self, path, bucket, key):
            plain.append(key)

    monkeypatch.setattr(process, "S3_CLIENT", Client())
    monkeypatch.setattr(process, "upload_file_to_s3", lambda path, bucket, prefix: tagged.append((prefix, path)))
    run_main("2025-09-27", "2026-01-14", "--bucket", "bucket", "--bucket-prefix", "job")
    names = ["077_024_20250927_20260114_swe_change.tif", "077_024_20260114_swe.tif"]
    assert plain == [f"nearest_neighbor_swe_retrieval/077/024/{name}" for name in names]
    # The job's copy is one zip holding both GeoTIFFs, since HyP3 does not list .tif products
    ((prefix, zip_path),) = tagged
    assert (prefix, zip_path.name) == ("job", "077_024_20250927_20260114_swe.zip")
    with zipfile.ZipFile(zip_path) as archive:
        assert archive.namelist() == names
