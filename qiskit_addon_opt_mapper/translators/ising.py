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

"""Translator between an Ising Hamiltonian and a optimization problem."""

import itertools

import numpy as np
from qiskit.quantum_info import Pauli, SparsePauliOp

from qiskit_addon_opt_mapper.exceptions import OptimizationError
from qiskit_addon_opt_mapper.problems.base_optimization_problem import BaseOptimizationProblem
from qiskit_addon_opt_mapper.problems.optimization_objective import OptimizationObjective
from qiskit_addon_opt_mapper.problems.optimization_problem import OptimizationProblem


def to_ising(optimization_problem: OptimizationProblem) -> tuple[SparsePauliOp, float]:
    """Return the Ising Hamiltonian of this problem.

    Variables are mapped to qubits in qiskit order, i.e.,
    i-th variable is mapped to index n-i in the pauli string, where
    n is the total number of variables.

    Args:
        optimization_problem: The problem to be translated.

    Returns:
        A tuple (qubit_op, offset) comprising the qubit operator for the problem
        and offset for the constant value in the Ising Hamiltonian.

    Raises:
        OptimizationError: If variables are neither only binary nor only spin.
        OptimizationError: If constraints exist in the problem.
    """
    return _objective_to_ising(optimization_problem, optimization_problem.objective)


def _validate_problem_for_ising(problem: BaseOptimizationProblem) -> None:
    """Validate that problem has no constraints and contains only binary or spin variables."""
    if problem.linear_constraints or problem.quadratic_constraints:
        raise OptimizationError(
            "There must be no constraint in the problem. "
            "You can use `OptimizationProblemToQubo` converter "
            "to convert constraints to penalty terms of the objective function."
        )

    num_vars = problem.get_num_vars()
    if not (num_vars == problem.get_num_binary_vars() or num_vars == problem.get_num_spin_vars()):
        raise OptimizationError(
            "The problem must contain either only binary variables or only spin variables. "
            "You can use `OptimizationProblemToHubo` converter "
            "to convert integer variables to binary variables. "
            "And you can use `OptimizationProblemToQubo` converter "
            "to convert continuous variables to binary variables."
        )


def to_isings(optimization_problem: BaseOptimizationProblem) -> list[tuple[SparsePauliOp, float]]:
    """Return one Ising Hamiltonian per objective of this problem.

    Variables are mapped to qubits in qiskit order, i.e.,
    i-th variable is mapped to index n-i in the pauli string, where
    n is the total number of variables.

    Args:
        optimization_problem: The problem to be translated.

    Returns:
        A list of tuples (qubit_op, offset), one per objective of the problem in objective
        order. An :class:`~qiskit_addon_opt_mapper.OptimizationProblem` yields a list of one
        tuple.

    Raises:
        OptimizationError: If variables are neither only binary nor only spin.
        OptimizationError: If constraints exist in the problem.
    """
    _validate_problem_for_ising(optimization_problem)
    return [
        _objective_to_ising(optimization_problem, objective, validate=False)
        for objective in optimization_problem._iter_objectives()  # pylint: disable=protected-access
    ]


def _objective_to_ising(
    problem: BaseOptimizationProblem, objective: OptimizationObjective, validate: bool = True
) -> tuple[SparsePauliOp, float]:
    """Return the Ising Hamiltonian of a single objective of a problem.

    Args:
        problem: The problem providing the variables and constraints.
        objective: The objective to be translated.
        validate: Whether to validate the problem. Pass ``False`` only if the caller
            has already called :func:`_validate_problem_for_ising` on ``problem``.

    Returns:
        A tuple (qubit_op, offset) comprising the qubit operator for the objective
        and offset for the constant value in the Ising Hamiltonian.

    Raises:
        OptimizationError: If ``validate`` is true and variables are neither only binary
            nor only spin.
        OptimizationError: If ``validate`` is true and constraints exist in the problem.
    """
    if validate:
        _validate_problem_for_ising(problem)

    if problem.get_num_vars() == problem.get_num_binary_vars():
        # if all variables are binary variables
        # initialize Hamiltonian.
        num_vars = problem.get_num_vars()
        pauli_list = []
        offset = 0.0
        zero = np.zeros(num_vars, dtype=bool)

        # set a sign corresponding to a maximized or minimized problem.
        # sign == 1 is for minimized problem. sign == -1 is for maximized problem.
        sense = objective.sense.value

        # convert a constant part of the objective function into Hamiltonian.
        offset += objective.constant * sense

        # convert linear terms of the objective function into Hamiltonian.
        for idx, coef in objective.linear.to_dict().items():
            z_p = zero.copy()
            weight = coef * sense / 2
            z_p[idx] = True

            pauli_list.append(SparsePauliOp(Pauli((z_p, zero)), -weight))
            offset += weight

        # convert quadratic terms of the objective function into Hamiltonian.
        for (
            i,
            j,
        ), quadratic_exp in objective.quadratic.to_dict().items():
            weight = quadratic_exp * sense / 4

            if i == j:
                offset += weight
            else:
                z_p = zero.copy()
                z_p[i] = True
                z_p[j] = True
                pauli_list.append(SparsePauliOp(Pauli((z_p, zero)), weight))

            z_p = zero.copy()
            z_p[i] = True
            pauli_list.append(SparsePauliOp(Pauli((z_p, zero)), -weight))

            z_p = zero.copy()
            z_p[j] = True
            pauli_list.append(SparsePauliOp(Pauli((z_p, zero)), -weight))

            offset += weight

        # convert higher order terms of the objective function into Hamiltonian.
        for (  # type: ignore
            degree,
            high_order_exp,
        ) in objective.higher_order.items():
            # For each binary term of order k we get Pauli spins with orders ranging from 0 to k due
            # to the expansion (1-z0)(1-z1)(1-z2) ... / 2**k for a term x0x1x2..., for example.
            for variables, coef in high_order_exp.to_dict().items():  # type: ignore
                for i in range(1, degree + 1):
                    for comb in itertools.combinations(variables, i):
                        weight = coef * sense * (-1) ** (i) / (2 ** (degree))
                        # enumerate all combinations of i elements in variables
                        # and add corresponding Pauli terms.
                        # For example, if variables=(0,1,2) and i=1,
                        # comb takes (0,), (1,), and (2,)
                        # and we add IIZ, IZI, and ZII to pauli_list.
                        z_p = zero.copy()
                        for idx in comb:  # type: ignore
                            z_p[idx] = not z_p[idx]
                        pauli_list.append(SparsePauliOp(Pauli((z_p, zero)), weight))
                offset += coef * sense / (2 ** (degree))

    elif problem.get_num_vars() == problem.get_num_spin_vars():
        # if all variables are spin variables
        # initialize Hamiltonian.
        num_vars = problem.get_num_vars()
        pauli_list = []
        offset = 0.0
        zero = np.zeros(num_vars, dtype=bool)

        # set a sign corresponding to a maximized or minimized problem.
        # sign == 1 is for minimized problem. sign == -1 is for maximized problem.
        sense = objective.sense.value

        # convert a constant part of the objective function into Hamiltonian.
        offset += objective.constant * sense

        # convert linear terms of the objective function into Hamiltonian.
        for idx, coef in objective.linear.to_dict().items():
            z_p = zero.copy()
            z_p[idx] = True

            pauli_list.append(SparsePauliOp(Pauli((z_p, zero)), coef * sense))

        # convert quadratic terms of the objective function into Hamiltonian.
        for (
            i,
            j,
        ), coef in objective.quadratic.to_dict().items():
            if i == j:
                offset += coef * sense
            else:
                z_p = zero.copy()
                z_p[i] = True
                z_p[j] = True
                pauli_list.append(SparsePauliOp(Pauli((z_p, zero)), coef * sense))

        # convert higher order terms of the objective function into Hamiltonian.
        for (  # type: ignore
            _degree,
            high_order_exp,
        ) in objective.higher_order.items():
            for variables, coef in high_order_exp.to_dict().items():  # type: ignore
                z_p = zero.copy()
                for idx in variables:
                    z_p[idx] = not z_p[idx]
                pauli_list.append(SparsePauliOp(Pauli((z_p, zero)), coef * sense))

    else:
        raise OptimizationError(
            "The problem must contain either only binary variables or only spin variables. "
            "You can use `OptimizationProblemToHubo` converter "
            "to convert integer variables to binary variables. "
        )

    if pauli_list:
        # Remove paulis whose coefficients are zeros.
        qubit_op = sum(pauli_list).simplify(atol=0)
    else:
        # If there is no variable, we set num_nodes=1 so that qubit_op should be an operator.
        # If num_nodes=0, I^0 = 1 (int).
        num_vars = max(1, num_vars)
        qubit_op = SparsePauliOp("I" * num_vars, 0)

    return qubit_op, offset
