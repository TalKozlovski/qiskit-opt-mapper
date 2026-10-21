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
"""Test BaseOptimizationProblem, the surface OptimizationProblem inherits from it."""

import numpy as np
import pytest
from qiskit_addon_opt_mapper import (
    INFINITY,
    BaseOptimizationProblem,
    OptimizationError,
    OptimizationProblem,
)
from qiskit_addon_opt_mapper.problems import ObjSense, Variable, VarType

# The tests keep the `cls` parameter so that further concrete subclasses can be added to the list.
PROBLEM_CLASSES = [OptimizationProblem]
problem_class = pytest.mark.parametrize(
    "cls", PROBLEM_CLASSES, ids=[c.__name__ for c in PROBLEM_CLASSES]
)


# --------------------------------------------------------------------------------------
# Abstractness and hierarchy
# --------------------------------------------------------------------------------------


def test_base_is_abstract():
    """BaseOptimizationProblem cannot be instantiated directly."""
    with pytest.raises(TypeError):
        BaseOptimizationProblem("p")


@problem_class
def test_is_subclass_of_base(cls):
    """The concrete problem classes are BaseOptimizationProblem instances."""
    assert isinstance(cls(), BaseOptimizationProblem)
    assert issubclass(cls, BaseOptimizationProblem)


@problem_class
def test_is_multi_objective_flag(cls):
    """A problem holding a single objective is not multi-objective."""
    assert cls().is_multi_objective is False


# --------------------------------------------------------------------------------------
# Name, status
# --------------------------------------------------------------------------------------


@problem_class
def test_name(cls):
    """The problem name round-trips through the constructor and the setter."""
    assert cls().name == ""
    problem = cls("my problem")
    assert problem.name == "my problem"
    problem.name = "renamed"
    assert problem.name == "renamed"


@problem_class
def test_name_not_printable_warns(cls):
    """A non-printable name warns, both from the constructor and from the setter."""
    with pytest.warns(UserWarning, match="Problem name is not printable"):
        problem = cls("\n")
    assert problem.name == "\n"

    problem2 = cls()
    with pytest.warns(UserWarning, match="Problem name is not printable"):
        problem2.name = "\n"


@problem_class
def test_status(cls):
    """A freshly built problem is VALID."""
    problem = cls()
    assert problem.status == cls.Status.VALID
    assert problem.status == BaseOptimizationProblem.Status.VALID


# --------------------------------------------------------------------------------------
# Variables
# --------------------------------------------------------------------------------------


@problem_class
@pytest.mark.parametrize(
    ("method", "vartype", "bounds"),
    [
        ("continuous_var", VarType.CONTINUOUS, (0, INFINITY)),
        ("binary_var", VarType.BINARY, (0, 1)),
        ("integer_var", VarType.INTEGER, (0, INFINITY)),
        ("spin_var", VarType.SPIN, (-1, 1)),
    ],
)
def test_single_var_creation(cls, method, vartype, bounds):
    """Each single-variable factory creates a variable of the right type and bounds."""
    problem = cls()
    var = getattr(problem, method)(name="v")
    assert isinstance(var, Variable)
    assert var.name == "v"
    assert var.vartype is vartype
    assert (var.lowerbound, var.upperbound) == bounds
    assert problem.get_num_vars() == 1
    assert problem.variables == [var]
    assert problem.variables_index == {"v": 0}


@problem_class
@pytest.mark.parametrize("method", ["continuous_var", "binary_var", "integer_var", "spin_var"])
def test_single_var_default_name(cls, method):
    """Omitting the name falls back to the auto-generated `x0`, `x1`, ... sequence."""
    problem = cls()
    first = getattr(problem, method)()
    second = getattr(problem, method)()
    assert [first.name, second.name] == ["x0", "x1"]


@problem_class
@pytest.mark.parametrize(
    ("method", "vartype"),
    [
        ("continuous_var_dict", VarType.CONTINUOUS),
        ("binary_var_dict", VarType.BINARY),
        ("integer_var_dict", VarType.INTEGER),
        ("spin_var_dict", VarType.SPIN),
    ],
)
def test_var_dict_creation(cls, method, vartype):
    """The `*_var_dict` factories return a name -> variable mapping."""
    problem = cls()
    result = getattr(problem, method)(3, name="v")
    assert isinstance(result, dict)
    assert list(result) == ["v0", "v1", "v2"]
    assert all(v.vartype is vartype for v in result.values())
    assert problem.get_num_vars() == 3


@problem_class
@pytest.mark.parametrize(
    ("method", "vartype"),
    [
        ("continuous_var_list", VarType.CONTINUOUS),
        ("binary_var_list", VarType.BINARY),
        ("integer_var_list", VarType.INTEGER),
        ("spin_var_list", VarType.SPIN),
    ],
)
def test_var_list_creation(cls, method, vartype):
    """The `*_var_list` factories return a list of variables."""
    problem = cls()
    result = getattr(problem, method)(3, name="v")
    assert isinstance(result, list)
    assert [v.name for v in result] == ["v0", "v1", "v2"]
    assert all(v.vartype is vartype for v in result)
    assert problem.get_num_vars() == 3


@problem_class
def test_var_dict_with_sequence_keys(cls):
    """A sequence of keys is substituted into `key_format`."""
    problem = cls()
    result = problem.binary_var_dict(["a", "b"], name="v", key_format="_{}")
    assert list(result) == ["v_a", "v_b"]


@problem_class
def test_duplicate_var_name_raises(cls):
    """Reusing a variable name is an error."""
    problem = cls()
    problem.binary_var("x")
    with pytest.raises(OptimizationError, match="Variable name already exists"):
        problem.binary_var("x")


@problem_class
def test_non_positive_keys_raises(cls):
    """Asking for a non-positive number of variables is an error."""
    problem = cls()
    with pytest.raises(OptimizationError, match="non-positive number of variables"):
        problem.binary_var_list(0)


@problem_class
@pytest.mark.parametrize(
    ("key_format", "match"),
    [
        ("{{}}", "nested substitutions"),
        ("{}{}", "more than one substitution"),
    ],
)
def test_bad_key_format_raises(cls, key_format, match):
    """`key_format` must contain at most one, non-nested substitution."""
    problem = cls()
    with pytest.raises(OptimizationError, match=match):
        problem.binary_var_list(2, key_format=key_format)


@problem_class
def test_get_variable_by_index_and_name(cls):
    """`get_variable` accepts an index and a name."""
    problem = cls()
    x = problem.binary_var("x")
    y = problem.binary_var("y")
    assert problem.get_variable(0) is x
    assert problem.get_variable(1) is y
    assert problem.get_variable("x") is x
    assert problem.get_variable("y") is y


@problem_class
def test_get_num_vars_by_type(cls):
    """The per-type variable counters agree with the variables created."""
    problem = cls()
    problem.continuous_var_list(1, name="c")
    problem.binary_var_list(2, name="b")
    problem.integer_var_list(3, name="i")
    problem.spin_var_list(4, name="s")
    assert problem.get_num_vars() == 10
    assert problem.get_num_continuous_vars() == 1
    assert problem.get_num_binary_vars() == 2
    assert problem.get_num_integer_vars() == 3
    assert problem.get_num_spin_vars() == 4


# --------------------------------------------------------------------------------------
# Constraints: the three families behave the same way
# --------------------------------------------------------------------------------------


@problem_class
def test_linear_constraints(cls):
    """Add / get / count / remove for linear constraints, including index rebuild."""
    problem = cls()
    problem.binary_var("x")
    problem.binary_var("y")

    c0 = problem.linear_constraint({"x": 1}, "<=", 1)
    c1 = problem.linear_constraint({"y": 1}, ">=", 0, name="named")
    assert [c.name for c in problem.linear_constraints] == ["c0", "named"]
    assert problem.linear_constraints_index == {"c0": 0, "named": 1}
    assert problem.get_num_linear_constraints() == 2
    assert problem.get_linear_constraint(0) is c0
    assert problem.get_linear_constraint("named") is c1

    problem.remove_linear_constraint("c0")
    assert [c.name for c in problem.linear_constraints] == ["named"]
    assert problem.linear_constraints_index == {"named": 0}
    assert problem.get_linear_constraint(0) is c1


@problem_class
def test_quadratic_constraints(cls):
    """Add / get / count / remove for quadratic constraints, including index rebuild."""
    problem = cls()
    problem.binary_var("x")
    problem.binary_var("y")

    q0 = problem.quadratic_constraint({"x": 1}, {("x", "y"): 1}, "<=", 1)
    q1 = problem.quadratic_constraint(quadratic={("y", "y"): 1}, name="named")
    assert [c.name for c in problem.quadratic_constraints] == ["q0", "named"]
    assert problem.quadratic_constraints_index == {"q0": 0, "named": 1}
    assert problem.get_num_quadratic_constraints() == 2
    assert problem.get_quadratic_constraint(0) is q0
    assert problem.get_quadratic_constraint("named") is q1

    problem.remove_quadratic_constraint(0)
    assert problem.quadratic_constraints_index == {"named": 0}
    assert problem.get_quadratic_constraint(0) is q1


@problem_class
def test_higher_order_constraints(cls):
    """Add / get / count / remove for higher-order constraints, including index rebuild."""
    problem = cls()
    problem.binary_var("x")
    problem.binary_var("y")
    problem.binary_var("z")

    h0 = problem.higher_order_constraint(higher_order={3: {("x", "y", "z"): 1.0}})
    h1 = problem.higher_order_constraint(higher_order={3: {("x", "y", "z"): 2.0}}, name="named")
    assert [c.name for c in problem.higher_order_constraints] == ["h0", "named"]
    assert problem.higher_order_constraints_index == {"h0": 0, "named": 1}
    assert problem.get_num_higher_order_constraints() == 2
    assert problem.get_higher_order_constraint(0) is h0
    assert problem.get_higher_order_constraint("named") is h1
    assert list(problem.iter_higher_order_constraints()) == [h0, h1]

    problem.remove_higher_order_constraint("h0")
    assert problem.higher_order_constraints_index == {"named": 0}
    assert problem.get_higher_order_constraint(0) is h1


@problem_class
@pytest.mark.parametrize(
    ("method", "match"),
    [
        ("linear_constraint", "Linear constraint's name already exists"),
        ("quadratic_constraint", "Quadratic constraint name already exists"),
    ],
)
def test_duplicate_constraint_name_raises(cls, method, match):
    """Reusing a constraint name is an error."""
    problem = cls()
    problem.binary_var("x")
    getattr(problem, method)(name="dup")
    with pytest.raises(OptimizationError, match=match):
        getattr(problem, method)(name="dup")


@problem_class
def test_duplicate_higher_order_constraint_name_raises(cls):
    """Reusing a higher-order constraint name is an error."""
    problem = cls()
    problem.binary_var("x")
    problem.binary_var("y")
    problem.binary_var("z")
    higher_order = {3: {("x", "y", "z"): 1.0}}
    problem.higher_order_constraint(higher_order=higher_order, name="dup")
    with pytest.raises(OptimizationError, match="Higher-order constraint name already exists"):
        problem.higher_order_constraint(higher_order=higher_order, name="dup")


# --------------------------------------------------------------------------------------
# clear()
# --------------------------------------------------------------------------------------


@problem_class
def test_clear_resets_everything(cls):
    """`clear` empties variables, constraints, the name and the objective."""
    problem = cls("p")
    problem.binary_var("x")
    problem.binary_var("y")
    problem.binary_var("z")
    problem.linear_constraint({"x": 1}, "<=", 1)
    problem.quadratic_constraint(quadratic={("x", "y"): 1})
    problem.higher_order_constraint(higher_order={3: {("x", "y", "z"): 1.0}})
    problem.minimize(linear={"x": 1})

    problem.clear()

    assert problem.name == ""
    assert problem.status == cls.Status.VALID
    assert problem.get_num_vars() == 0
    assert problem.variables_index == {}
    assert problem.get_num_linear_constraints() == 0
    assert problem.linear_constraints_index == {}
    assert problem.get_num_quadratic_constraints() == 0
    assert problem.quadratic_constraints_index == {}
    assert problem.get_num_higher_order_constraints() == 0
    assert problem.higher_order_constraints_index == {}

    assert problem.objective.linear.to_dict() == {}
    assert problem.objective.constant == 0.0


# --------------------------------------------------------------------------------------
# Feasibility
# --------------------------------------------------------------------------------------


@problem_class
def test_get_feasibility_info_feasible(cls):
    """A solution within bounds and satisfying the constraints is feasible."""
    problem = cls()
    problem.binary_var("x")
    problem.binary_var("y")
    problem.linear_constraint({"x": 1, "y": 1}, "<=", 1, name="c0")

    feasible, bad_vars, bad_csts = problem.get_feasibility_info([1, 0])
    assert feasible is True
    assert bad_vars == []
    assert bad_csts == []
    assert problem.is_feasible([1, 0]) is True


@problem_class
def test_get_feasibility_info_violations(cls):
    """Out-of-bounds variables and violated constraints are both reported."""
    problem = cls()
    problem.binary_var("x")
    problem.integer_var(0, 5, "y")
    problem.linear_constraint({"x": 1, "y": 1}, "<=", 1, name="c0")

    feasible, bad_vars, bad_csts = problem.get_feasibility_info([1, 4])
    assert feasible is False
    assert bad_vars == []
    assert [c.name for c in bad_csts] == ["c0"]

    feasible, bad_vars, _ = problem.get_feasibility_info([1, 9])
    assert feasible is False
    assert [v.name for v in bad_vars] == ["y"]
    assert problem.is_feasible([1, 9]) is False


@problem_class
def test_get_feasibility_info_length_mismatch_raises(cls):
    """A solution vector of the wrong length is an error."""
    problem = cls()
    problem.binary_var("x")
    with pytest.raises(OptimizationError, match="does not match the number of"):
        problem.get_feasibility_info([1, 0])


@problem_class
def test_get_feasibility_info_accepts_ndarray(cls):
    """`get_feasibility_info` accepts a numpy array as well as a list."""
    problem = cls()
    problem.binary_var("x")
    assert problem.is_feasible(np.array([1])) is True


# --------------------------------------------------------------------------------------
# _copy_from / _new_empty
# --------------------------------------------------------------------------------------


@problem_class
def test_copy_from_reparents_elements(cls):
    """`_copy_from` re-parents variables, constraints and the objective onto the new problem."""
    source = cls("source")
    source.binary_var("x")
    source.binary_var("y")
    source.linear_constraint({"x": 1}, "<=", 1, name="c0")
    source.quadratic_constraint(quadratic={("x", "y"): 1}, name="q0")
    source.minimize(linear={"x": 1})

    target = cls()
    target._copy_from(source, include_name=True)

    assert target.name == "source"
    assert target.get_num_vars() == 2
    for var in target.variables:
        assert var.optimization_problem is target
    for cst in target.linear_constraints + target.quadratic_constraints:
        assert cst.optimization_problem is target
    objectives = list(target._iter_objectives())
    assert objectives
    for obj in objectives:
        assert obj.optimization_problem is target


@problem_class
def test_copy_from_excluding_name(cls):
    """`_copy_from` can leave the target's own name in place."""
    source = cls("source")
    target = cls("target")
    target._copy_from(source, include_name=False)
    assert target.name == "target"


@problem_class
def test_new_empty_preserves_class_and_name(cls):
    """`_new_empty` returns an empty problem of the same concrete class and name."""
    problem = cls("p")
    problem.binary_var("x")
    problem.linear_constraint({"x": 1}, "<=", 1)

    fresh = problem._new_empty()
    assert type(fresh) is cls
    assert fresh.name == "p"
    assert fresh.get_num_vars() == 0
    assert fresh.get_num_linear_constraints() == 0


# --------------------------------------------------------------------------------------
# Objective hooks, repr and str
# --------------------------------------------------------------------------------------


def test_repr_of_empty_problem():
    """The empty-problem repr is byte-identical to the one before the base class existed."""
    assert (
        repr(OptimizationProblem("p"))
        == "<OptimizationProblem: minimize 0, 0 variables, 0 constraints, 'p'>"
    )


def test_repr_and_str_of_populated_problem():
    """repr and str render the objective, variable count, constraint count and name."""
    problem = OptimizationProblem("p")
    problem.binary_var("x")
    problem.binary_var("y")
    problem.linear_constraint({"x": 1}, "<=", 1)
    problem.maximize(linear={"x": 1, "y": 2})
    assert (
        repr(problem) == "<OptimizationProblem: maximize x + 2*y, 2 variables, 1 constraints, 'p'>"
    )
    assert str(problem) == "maximize x + 2*y (2 variables, 1 constraints, 'p')"


@problem_class
def test_iter_objectives_yields_the_objective(cls):
    """`_iter_objectives` yields the single objective, and follows `minimize` replacing it."""
    problem = cls()
    assert list(problem._iter_objectives()) == [problem.objective]
    problem.binary_var("x")
    problem.minimize(linear={"x": 1})
    assert list(problem._iter_objectives()) == [problem.objective]


@problem_class
@pytest.mark.parametrize("sense", [ObjSense.MINIMIZE, ObjSense.MAXIMIZE])
def test_set_objective_from_parts(cls, sense):
    """`_set_objective_from_parts` rebuilds the objective in the requested sense."""
    problem = cls()
    problem.binary_var("x")
    problem._set_objective_from_parts(
        name="",
        constant=3.0,
        linear={"x": 2},
        quadratic={},
        higher_order={},
        sense=sense,
    )
    assert problem.objective.sense is sense
    assert problem.objective.constant == 3.0
    assert problem.objective.linear.to_dict() == {0: 2}
    assert problem.objective.optimization_problem is problem
