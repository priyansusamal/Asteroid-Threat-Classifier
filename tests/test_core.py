import numpy as np, pandas as pd
from src.simulation import orbit as O
from src.preprocessing.pipeline import clean, validate_schema


def test_circular_orbit_radius():
    r, v = O.elements_to_state(1.0, 0.0, 0, 0, 0, 0)
    assert abs(np.linalg.norm(r) - 1) < 1e-12
    assert abs(np.linalg.norm(v) - O.K) < 1e-9


def test_energy_conservation_two_body():
    el = dict(a=1.5, e=0.4, i=10, om=40, w=70, ma=15)
    res = O.propagate(**el, epoch_jd=2460000.5, years=3, include_earth=False)
    assert res.energy_drift < 1e-8


def test_apsides():
    assert O.apsides(2.0, 0.5) == (1.0, 3.0)


def test_earth_distance_about_one_au():
    assert 0.98 < np.linalg.norm(O.earth_position(O.J2000 + 100)[0]) < 1.02


def test_schema_and_clean():
    df = pd.DataFrame({"a": [1.2, -1], "e": [.2, .1], "i": [5, 3], "om": [1, 2], "w": [3, 4], "ma": [5, 6], "pha": ["Y", "N"]})
    assert validate_schema(df)["experiment_b_ready"]
    out, rep = clean(df)
    assert len(out) == 1 and rep["invalid_rows"] == 1
    assert not validate_schema(df.drop(columns="pha"))["experiment_b_ready"]
