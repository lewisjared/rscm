"""`rscm.run_one` of a patched member against the member's own spec."""

import pytest
import stages

import rscm
from rscm.fair import adapter
from rscm.magicc import magicc7

from . import full_run
from .test_fair import CALIBRATION_MEMBERS, _assert_same_timeseries, calibration
from .test_fair_adapter import SPEC_MEMBER, TABLE, inputs, structure
from .test_magicc_adapter import structure as magicc7_structure
from .test_magicc_adapter import translated


def test_ar6_member_matches_its_own_spec() -> None:
    """Member 126 patched onto member 0's spec runs as member 126's own spec."""
    base, run = full_run.load_ar6(0), full_run.load_ar6(126)
    model = rscm.run_one(
        magicc7,
        magicc7_structure(base),
        full_run.magicc7_emissions(run),
        run.time_axis,
        parameters=full_run.ar6_config(126),
    )
    _assert_same_timeseries(model, translated(run))


def test_fair_member_matches_its_own_spec() -> None:
    member = CALIBRATION_MEMBERS[1]
    assert member != SPEC_MEMBER
    base = structure(scale=True)
    model = rscm.run_one(
        adapter,
        base,
        inputs(),
        base["time_axis"],
        parameters=TABLE.loc[member].to_dict(),
    )
    expected = stages.run_fair(
        calibration()[member],
        inputs(),
        base["time_axis"],
        scale_prescribed_forcing=True,
    )
    _assert_same_timeseries(model, expected)


def test_fair_member_with_a_zero_coefficient_needs_its_own_spec() -> None:
    base = structure(scale=True)
    parameters = {**TABLE.loc[CALIBRATION_MEMBERS[1]].to_dict(), "aci_shape[Sulfur]": 0}
    with pytest.raises(ValueError, match="needs its own spec"):
        rscm.run_one(adapter, base, inputs(), base["time_axis"], parameters=parameters)


def test_rejects_an_unknown_parameter() -> None:
    run = full_run.load_default()
    with pytest.raises(ValueError, match="'ch4_tausoil' is not a parameter"):
        rscm.run_one(
            magicc7,
            magicc7_structure(run),
            full_run.magicc7_emissions(run),
            run.time_axis,
            parameters={"ch4_tausoil": 150.0},
        )
