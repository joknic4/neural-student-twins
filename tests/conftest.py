"""Zajednički podaci za testove: mali skup zadataka iz svake familije, D1–D8 i FrcSub 20."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from twins.families import FAMILIES, generate_diagnostic, generate_family, generate_frcsub
from twins.generate import _number_ladder

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def config():
    return yaml.safe_load((ROOT / "configs" / "frcsub_v1.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def family_tasks(config, frcsub_tasks, diagnostic_tasks):
    # Kao u generatoru: instance ne smeju da budu jednake originalima ni D zadacima.
    exclude = {t.text for t in frcsub_tasks + diagnostic_tasks}
    rng = np.random.default_rng(7)
    return {f.id: generate_family(f, rng, _number_ladder(config, f)[0], 8, exclude)
            for f in FAMILIES}


@pytest.fixture(scope="session")
def diagnostic_tasks(config):
    rng = np.random.default_rng(config["diagnostic_seed"])
    return generate_diagnostic(rng, config["numbers"], config["diagnostic_per_skill"])


@pytest.fixture(scope="session")
def frcsub_tasks(config):
    return generate_frcsub(ROOT / config["paths"]["frcsub_items"])
