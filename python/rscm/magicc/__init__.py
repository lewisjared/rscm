"""MAGICC climate model components.

This module provides component builders for MAGICC-derived climate processes,
organised by domain:

- Climate: [ClimateUDEBBuilder][] (upwelling-diffusion energy balance),
  [SeaLevelRiseBuilder][]
- Chemistry: [CH4ChemistryBuilder][], [CH4OxidationBuilder][],
  [N2OChemistryBuilder][], [HalocarbonChemistryBuilder][]
- Carbon: [TerrestrialCarbonBuilder][], [OceanCarbonBuilder][],
  [CO2BudgetBuilder][], [PermafrostBuilder][]
- Forcing: [GHGForcingBuilder][], [OzoneForcingBuilder][],
  [NitrateCloudForcingBuilder][], [ForcingAggregationBuilder][]

Two models couple them:

- [rscm.magicc.emissions_driven][] calculates concentrations from emissions,
  after an optional period of prescribed concentrations.
- [rscm.magicc.concentration_driven][] prescribes concentrations for the whole run.

Each has `setup_model`, which takes a configuration and prescribed inputs
(see [rscm.magicc.model][]) and returns a [ModelSetup][rscm.spec.ModelSetup]
to inspect, build and run.
[from_magicc7][rscm.magicc.full.from_magicc7] translates a MAGICC7 configuration,
its input files and emissions into them,
and [with_lags][rscm.magicc.model.with_lags] adds MAGICC7's feedback lags to a builder.
[rscm.magicc.magicc7][] splits the translation into a spec, which compiles once,
and each scenario's inputs.
"""

from rscm._lib.magicc import (
    CH4ChemistryBuilder,
    CH4OxidationBuilder,
    ClimateUDEBBuilder,
    CO2BudgetBuilder,
    ForcingAggregationBuilder,
    GHGForcingBuilder,
    HalocarbonChemistryBuilder,
    N2OChemistryBuilder,
    NitrateCloudForcingBuilder,
    OceanCarbonBuilder,
    OzoneForcingBuilder,
    PermafrostBuilder,
    SeaLevelRiseBuilder,
    TerrestrialCarbonBuilder,
)
from rscm.magicc import concentration_driven, emissions_driven, magicc7
from rscm.magicc.full import from_magicc7
from rscm.magicc.model import with_lags

__all__ = [
    "CH4ChemistryBuilder",
    "CH4OxidationBuilder",
    "CO2BudgetBuilder",
    "ClimateUDEBBuilder",
    "ForcingAggregationBuilder",
    "GHGForcingBuilder",
    "HalocarbonChemistryBuilder",
    "N2OChemistryBuilder",
    "NitrateCloudForcingBuilder",
    "OceanCarbonBuilder",
    "OzoneForcingBuilder",
    "PermafrostBuilder",
    "SeaLevelRiseBuilder",
    "TerrestrialCarbonBuilder",
    "concentration_driven",
    "emissions_driven",
    "from_magicc7",
    "magicc7",
    "with_lags",
]
