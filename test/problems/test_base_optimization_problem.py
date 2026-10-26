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
"""Tests specific to BaseOptimizationProblem (abstractness and hierarchy)."""

import pytest
from qiskit_addon_opt_mapper import BaseOptimizationProblem, OptimizationProblem


def test_base_is_abstract():
    """BaseOptimizationProblem cannot be instantiated directly."""
    with pytest.raises(TypeError):
        BaseOptimizationProblem("p")


def test_is_subclass_of_base():
    """OptimizationProblem is a subclass of BaseOptimizationProblem."""
    assert isinstance(OptimizationProblem(), BaseOptimizationProblem)
    assert issubclass(OptimizationProblem, BaseOptimizationProblem)


def test_repr_of_empty_problem():
    """The empty-problem repr is byte-identical to the one before the base class existed."""
    assert (
        repr(OptimizationProblem("p"))
        == "<OptimizationProblem: minimize 0, 0 variables, 0 constraints, 'p'>"
    )
