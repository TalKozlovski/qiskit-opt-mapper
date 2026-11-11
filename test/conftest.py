# This code is a Qiskit project.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.
"""Shared pytest configuration."""

from collections.abc import Iterator

import pytest
from qiskit_addon_opt_mapper.problems import optimization_objective


@pytest.fixture(autouse=True)
def _restore_optimization_objective_module() -> Iterator[None]:
    """Undo ``importlib.reload`` of ``optimization_objective`` after every test.

    A reload rebinds ``ObjSense`` and ``OptimizationObjective`` in that module to new classes
    while every other module keeps the old ones, so later tests that compare senses would fail.
    """
    saved = dict(vars(optimization_objective))
    yield
    vars(optimization_objective).update(saved)
