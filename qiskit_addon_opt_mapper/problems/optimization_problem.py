# This code is a Qiskit project.
#
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.


"""Optimization Problem."""

import logging
from collections.abc import Iterator

from numpy import ndarray
from qiskit.quantum_info import SparsePauliOp
from scipy.sparse import spmatrix

# The names below are imported for backward compatibility: they used to be bound at the module
# level of this module and are imported from here by other modules of the package.
from .base_optimization_problem import (  # noqa: F401
    BaseOptimizationProblem,
    CoeffLike,
    OptimizationProblemStatus,
)
from .constraint import Constraint, ConstraintSense  # noqa: F401
from .higher_order_constraint import HigherOrderConstraint  # noqa: F401
from .linear_constraint import LinearConstraint  # noqa: F401
from .optimization_objective import ObjSense, OptimizationObjective
from .optimization_problem_element import OptimizationProblemElement  # noqa: F401
from .quadratic_constraint import QuadraticConstraint  # noqa: F401
from .variable import Variable, VarType  # noqa: F401

logger = logging.getLogger(__name__)


class OptimizationProblem(BaseOptimizationProblem):
    """Optimization problem representation.

    This representation supports inequality and equality constraints,
    as well as continuous, binary, integer, and spin variables.
    """

    _objective: OptimizationObjective

    @property
    def objective(self) -> OptimizationObjective:
        """Returns the quadratic objective.

        Returns:
            The quadratic objective.
        """
        return self._objective

    def minimize(
        self,
        constant: float = 0.0,
        linear: ndarray | spmatrix | list[float] | dict[int | str, float] = None,
        quadratic: (
            ndarray | spmatrix | list[list[float]] | dict[tuple[int | str, int | str], float]
        ) = None,
        higher_order: CoeffLike | dict[int, CoeffLike] | None = None,
    ) -> None:
        """Sets an objective to be minimized."""
        self._objective = OptimizationObjective(
            self,
            constant=constant,
            linear=linear,
            quadratic=quadratic,
            sense=OptimizationObjective.Sense.MINIMIZE,
            higher_order=higher_order,  # type: ignore
        )

    def maximize(
        self,
        constant: float = 0.0,
        linear: ndarray | spmatrix | list[float] | dict[int | str, float] = None,
        quadratic: (
            ndarray | spmatrix | list[list[float]] | dict[tuple[int | str, int | str], float]
        ) = None,
        higher_order: CoeffLike | dict[int, CoeffLike] | None = None,
    ) -> None:
        """Sets an objective to be maximized."""
        self._objective = OptimizationObjective(
            self,
            constant=constant,
            linear=linear,
            quadratic=quadratic,
            sense=OptimizationObjective.Sense.MAXIMIZE,
            higher_order=higher_order,  # type: ignore
        )

    def to_ising(self) -> tuple[SparsePauliOp, float]:
        """Return the Ising Hamiltonian of this problem.

        Variables are mapped to qubits in qiskit order, i.e.,
        i-th variable is mapped to index n-i in the pauli string, where
        n is the total number of variables.


        Returns:
            qubit_op: The qubit operator for the problem
            offset: The constant value in the Ising Hamiltonian.

        Raises:
            OptimizationError: If a variable type is not binary.
            OptimizationError: If constraints exist in the problem.
        """
        # pylint: disable=cyclic-import
        from ..translators.ising import to_ising

        return to_ising(self)

    def _reset_objectives(self) -> None:
        """Resets the single objective of this problem to an empty one."""
        self._objective = OptimizationObjective(self)

    @property
    def is_multi_objective(self) -> bool:
        """Whether this problem holds a collection of objectives or a single one.

        Returns:
            ``False``, since an ``OptimizationProblem`` always holds exactly one objective.
        """
        return False

    def _iter_objectives(self) -> Iterator[OptimizationObjective]:
        """Iterates over the objectives of this problem in objective order.

        Returns:
            An iterator yielding the single objective of this problem.
        """
        yield self._objective

    def _set_objective_from_parts(  # pylint: disable=too-many-positional-arguments
        self,
        name: str,
        constant: float,
        linear: ndarray | spmatrix | list[float] | dict[int | str, float],
        quadratic: (
            ndarray | spmatrix | list[list[float]] | dict[tuple[int | str, int | str], float]
        ),
        higher_order: dict[int, CoeffLike],
        sense: ObjSense,
    ) -> None:
        """Replaces the single objective of this problem by one built from its parts.

        Args:
            name: The name of the objective. Unused until objectives can be named.
            constant: The constant part of the objective function.
            linear: The coefficients for the linear part of the objective function.
            quadratic: The coefficients for the quadratic part of the objective function.
            higher_order: The coefficients for the higher-order part of the objective function,
                as a dictionary of ``{order: coeffs}``.
            sense: The sense of the objective function.
        """
        del name
        if sense == ObjSense.MINIMIZE:
            self.minimize(constant, linear, quadratic, higher_order)
        else:
            self.maximize(constant, linear, quadratic, higher_order)

    def _objectives_repr(self) -> str:
        """Renders the objective fragment of ``__repr__``.

        Returns:
            The truncated rendering of the single objective.
        """
        # pylint: disable=cyclic-import
        from ..translators.prettyprint import DEFAULT_TRUNCATE, expr2str

        objective = self._objective
        expr_str = expr2str(
            constant=objective.constant,
            linear=objective.linear,
            quadratic=objective.quadratic,
            higher_order=objective.higher_order,
            truncate=DEFAULT_TRUNCATE,
        )
        return f"{objective.sense.name.lower()} {expr_str}"

    def _objectives_str(self) -> str:
        """Renders the objective fragment of ``__str__``.

        Returns:
            The rendering of the single objective.
        """
        return str(self._objective)
