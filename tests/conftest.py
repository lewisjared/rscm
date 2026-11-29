import numpy as np
import pytest

from rscm._lib.core import InterpolationStrategy, TimeAxis, Timeseries
from rscm.magicc import emissions_driven, model
from rscm.names import ERF_F_GASES


@pytest.fixture()
def time_axis():
    return TimeAxis.from_values(np.arange(1850.0, 2000.0, 5))


@pytest.fixture()
def timeseries():
    return Timeseries(
        values=np.arange(1850.0, 2001.0, 5),
        time_axis=TimeAxis.from_values(np.arange(1850.0, 2001.0, 5)),
        unit="K",
        interpolation_strategy=InterpolationStrategy.Next,
    )


@pytest.fixture()
def fgas_bits(monkeypatch):
    """Set up a MAGICC model and return the bits of its first F-gas forcing.

    That is the unrun model's value at the first time bound,
    with the bits of each value `_first_fgas_forcing` computed during setup.
    """

    def bits(config, inputs, time_axis):
        computed = []
        python = model._first_fgas_forcing

        def spy(*args):
            out = python(*args)
            computed.append(np.asarray(out[ERF_F_GASES]).view(np.uint64).tolist())
            return out

        monkeypatch.setattr(model, "_first_fgas_forcing", spy)
        setup = emissions_driven.setup_model(config, inputs, time_axis)
        timeseries = setup.build().timeseries()
        first = timeseries.get_four_box_timeseries_by_name(ERF_F_GASES).values()[0]
        return np.asarray(first).view(np.uint64).tolist(), computed

    return bits
