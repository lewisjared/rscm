"""A MAGICC7 run resumed from a mid-run record matches the uninterrupted run exactly."""

import numpy as np
import pytest
import stages

from regression import full_run
from rscm.core import Model, PrescribedLayout, Record
from rscm.magicc import full, magicc7


@pytest.fixture(scope="module")
def instantiate():
    """Make an unrun member of the default run's template on each call."""
    run = full_run.load_default()
    emissions = full_run.emissions(run)
    spec = magicc7.spec(
        stages.magicc7_structure(
            run.time_axis, emissions, input_files=full.load_inputs()
        )
    )
    data = stages.collection(magicc7.inputs(spec, emissions))
    template = spec.compile(run.time_axis, PrescribedLayout.of(data))
    scenario = template.prepare(data)
    return lambda: template.instantiate(scenario)


def _assert_identical(actual, expected):
    actual, expected = actual.timeseries(), expected.timeseries()
    assert actual.names() == expected.names()
    for name in expected.names():
        np.testing.assert_array_equal(
            actual[name].values(), expected[name].values(), err_msg=name
        )


@pytest.mark.parametrize(
    "resume",
    [
        lambda record: Model.restore(Record.from_json(record.to_json())),
        Model.branch,
    ],
    ids=["restore", "branch"],
)
def test_mid_run_record_resumes_to_the_uninterrupted_run(instantiate, resume):
    uninterrupted = instantiate()
    uninterrupted.run()

    model = instantiate()
    for _ in range(120):
        model.step()
    resumed = resume(model.checkpoint())
    resumed.run()

    _assert_identical(resumed, uninterrupted)
