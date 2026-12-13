import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DATA = Path(__file__).parent / "data"
EXPOSURES = ("x1", "x2", "x3")


@pytest.fixture(scope="session")
def cohort():
    """Synthetic cohort (6,000 participants, 120 locations) with the exact arrays used to freeze the reference."""
    with np.load(DATA / "synthetic_cohort.npz") as z:          # binary: exact values, no parsing
        return pd.DataFrame({k: z[k] for k in z.files})


@pytest.fixture(scope="session")
def surv(cohort):
    return (cohort["entry_age"].to_numpy(), cohort["exit_age"].to_numpy(), cohort["death"].to_numpy(),
            cohort["sex"].to_numpy())


@pytest.fixture(scope="session")
def ref():
    return json.loads((DATA / "reference_values.json").read_text())
