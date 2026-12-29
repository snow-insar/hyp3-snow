"""The corrected and referenced NISAR phase of one synthetic GUNW."""
import numpy as np
import shapely

import conftest as synthetic
from hyp3_snow.nisar_swe import get_referenced_nisar_phase
from hyp3_snow.phase_to_swe import swe_change_to_phase


def test_referenced_phase_is_the_phase_of_the_synthetic_swe_change(make_gunw, dem_path, fake_snotel):
    nisar = get_referenced_nisar_phase(make_gunw("2026-01-14", "2026-02-07"), dem_path)
    # The screens and the arbitrary offset are gone: what is left is the phase of the true SWE change
    true_swe_change = synthetic.true_swe_change("2026-01-14", "2026-02-07")
    expected = swe_change_to_phase(true_swe_change, synthetic.INCIDENCE_ANGLE, synthetic.WAVELENGTH)
    np.testing.assert_allclose(nisar.phase, expected, atol=1e-3)
    np.testing.assert_allclose(nisar.incidence_angle, synthetic.INCIDENCE_ANGLE, atol=1e-4)
    np.testing.assert_allclose(nisar.coherence, 0.8)


def test_referenced_phase_carries_what_describes_the_pair(make_gunw, dem_path, fake_snotel):
    nisar = get_referenced_nisar_phase(make_gunw("2026-01-14", "2026-02-07"), dem_path)
    assert nisar.attrs["epsg"] == synthetic.EPSG
    assert nisar.attrs["reference"] == "2026-01-14T12:46:20" and nisar.attrs["secondary"] == "2026-02-07T12:46:20"
    np.testing.assert_allclose(nisar.attrs["wavelength"], synthetic.WAVELENGTH)
    # The one station saw the whole arbitrary offset of the synthetic GUNW
    np.testing.assert_allclose(nisar.attrs["station_offsets"], [synthetic.PHASE_OFFSET], atol=1e-3)
    assert shapely.from_wkt(nisar.attrs["footprint"]).area > 0


def test_referenced_phase_can_be_saved(make_gunw, dem_path, fake_snotel, tmp_path):
    get_referenced_nisar_phase(make_gunw("2026-01-14", "2026-02-07"), dem_path).to_netcdf(tmp_path / "nisar.nc")
