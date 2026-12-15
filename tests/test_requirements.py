"""The training and serving environments must agree on the pickle-critical packages."""

import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Model B and cold-start pickles hold numpy/scipy/sklearn objects.
SHARED = ("numpy", "scipy", "scikit-learn")


def pins(name):
    out = {}
    with open(os.path.join(ROOT, name)) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            m = re.match(r"^([A-Za-z0-9_.\-\[\]]+)\s*(==|>=|<=|~=|>|<)?\s*([^\s;]*)", line)
            if m:
                out[m.group(1).lower()] = (m.group(2), m.group(3))
    return out


def test_training_and_serving_pin_the_same_versions():
    train, serve = pins("requirements.txt"), pins("requirements-serving.txt")
    for pkg in SHARED:
        assert pkg in train and pkg in serve, f"{pkg} missing from a requirements file"
        assert train[pkg][0] == "==" and serve[pkg][0] == "==", f"{pkg} must be pinned with =="
        assert train[pkg] == serve[pkg], \
            f"{pkg}: requirements.txt {train[pkg]} != requirements-serving.txt {serve[pkg]}"


def test_pytest_listed_for_ci():
    train = pins("requirements.txt")
    assert "pytest" in train and "pytest-cov" in train
