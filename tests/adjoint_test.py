from itertools import chain, repeat
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch.nn as nn
from pytest import approx

from problems import create_ivp, get_problem
from stubs import StubStepMethod, StubStepSizeController
from torchode import (
    AutoDiffAdjoint,
    BacksolveAdjoint,
    Dopri5,
    Euler,
    FixedStepController,
    InitialValueProblem,
    IntegralController,
    JointBacksolveAdjoint,
    ODETerm,
    PIDController,
    Status,
)


def test_evaluates_solution_at_evaluation_points():
    y, _, problem = get_problem("sine", [[0.0, 2.0], [2.0, 4.0], [0.5, 2.5]])
    step_method = StubStepMethod(y, Status.SUCCESS.value)
    step_size_controller = StubStepSizeController(0.3, 0.3, True, Status.SUCCESS.value)

    adjoint = AutoDiffAdjoint(step_method, step_size_controller)
    solution = adjoint.solve(problem)

    assert (solution.status == Status.SUCCESS.value).all()
    assert solution.stats["n_steps"].tolist() == [7, 7, 7]
    assert solution.stats["n_accepted"].tolist() == [7, 7, 7]
    assert solution.stats["n_initialized"].tolist() == [2, 2, 2]
    assert (solution.ts == problem.t_eval).all()
    assert (solution.ys == y(problem.t_eval)).all()


def test_odes_step_independently():
    y, _, problem = get_problem("sine", [[0.0, 0.15, 1.0], [1.0, 1.9, 2.0]])
    step_method = StubStepMethod(y, Status.SUCCESS.value)
    step_size_controller = StubStepSizeController(
        [0.1, 0.3], [0.5, 0.125], True, Status.SUCCESS.value
    )

    adjoint = AutoDiffAdjoint(step_method, step_size_controller)
    solution = adjoint.solve(problem)

    assert (solution.status == Status.SUCCESS.value).all()
    assert solution.stats["n_steps"].tolist() == [3, 7]
    assert solution.stats["n_accepted"].tolist() == [3, 7]
    assert solution.stats["n_initialized"].tolist() == [3, 3]
    assert (solution.ts == problem.t_eval).all()
    assert (solution.ys == y(problem.t_eval)).all()


def test_multiple_evaluation_points_in_single_step():
    y, _, problem = get_problem("sine", [[0.0, 0.25, 0.33, 1.0]])
    step_method = StubStepMethod(y, Status.SUCCESS.value)
    step_size_controller = StubStepSizeController(0.1, 0.5, True, Status.SUCCESS.value)

    adjoint = AutoDiffAdjoint(step_method, step_size_controller)
    solution = adjoint.solve(problem)

    assert (solution.status == Status.SUCCESS.value).all()
    assert solution.stats["n_steps"].tolist() == [3]
    assert solution.stats["n_accepted"].tolist() == [3]
    assert solution.stats["n_initialized"].tolist() == [4]
    assert (solution.ts == problem.t_eval).all()
    assert (solution.ys == y(problem.t_eval)).all()


def test_multiple_evals_on_the_last_step():
    # The first ODE will be evaluated twice in the first iteration and another two times
    # in the second iteration due to the third ODE
    y, _, problem = get_problem(
        "sine", [[0.0, 1.0], [0.9, 1.0], [0.9, 1.0]], t_start=[0.0] * 3, t_end=[1.0] * 3
    )
    step_method = StubStepMethod(y, Status.SUCCESS.value)
    step_size_controller = StubStepSizeController(
        [1.1, 1.1, 0.6], 0.6, True, Status.SUCCESS.value
    )

    adjoint = AutoDiffAdjoint(step_method, step_size_controller)
    solution = adjoint.solve(problem)

    assert (solution.status == Status.SUCCESS.value).all()
    assert solution.stats["n_steps"].tolist() == [1, 1, 2]
    assert solution.stats["n_accepted"].tolist() == [1, 1, 2]
    assert solution.stats["n_initialized"].tolist() == [2, 2, 2]
    assert (solution.ts == problem.t_eval).all()
    assert (solution.ys == y(problem.t_eval)).all()


def test_no_t_eval_evaluates_at_t_end():
    dy = lambda t, y: torch.ones_like(y)
    y0 = [[0.0], [1.0], [2.0]]
    t_start = [0.0, 5.0, 2.0]
    t_end = [10.0, 9.0, 4.5]
    term, problem = create_ivp(dy, y0, t_eval=None, t_start=t_start, t_end=t_end)
    step_method = Euler(term)
    dt = [0.5001, 0.2501, 1.0]
    step_size_controller = StubStepSizeController(dt, dt, True, Status.SUCCESS.value)

    adjoint = AutoDiffAdjoint(step_method, step_size_controller)
    solution = adjoint.solve(problem)

    assert (solution.status == Status.SUCCESS.value).all()
    assert solution.stats["n_steps"].tolist() == [20, 16, 3]
    assert solution.stats["n_accepted"].tolist() == [20, 16, 3]
    assert solution.stats["n_initialized"].tolist() == [1, 1, 1]
    assert solution.ts[:, 0].tolist() == t_end
    assert solution.ys[:, 0].numpy() == approx(
        (problem.y0 + (problem.t_end - problem.t_start)[:, None]).numpy()
    )


def test_finishing_on_the_last_allowed_step_is_success():
    y0 = torch.zeros((1, 1))
    y = lambda t, *args: y0
    problem = InitialValueProblem(y0, t_eval=torch.tensor([[0.0, 4.0]]))
    step_method = StubStepMethod(y, Status.SUCCESS.value)
    adjoint = AutoDiffAdjoint(step_method, FixedStepController(), max_steps=4)
    solution = adjoint.solve(problem, dt0=torch.ones(1))

    assert solution.status.tolist() == [Status.SUCCESS.value]
    assert solution.stats["n_steps"].tolist() == [4]


@pytest.mark.parametrize("with_t_eval", [False, True])
def test_terminates_after_max_steps(with_t_eval):
    y0 = torch.zeros((2, 1))
    t_eval = torch.tensor([[1.0, 4.9], [2.0, 13.0]])
    problem = InitialValueProblem(
        y0, t_eval[:, 0], t_eval[:, -1], t_eval if with_t_eval else None
    )
    y = lambda t, *args: y0[args[0]] if len(args) > 0 else y0
    step_method = StubStepMethod(y, Status.SUCCESS.value)
    adjoint = AutoDiffAdjoint(step_method, FixedStepController(), max_steps=7)
    solution = adjoint.solve(problem, dt0=torch.ones(2))

    assert solution.status.tolist() == [
        Status.SUCCESS.value,
        Status.REACHED_MAX_STEPS.value,
    ]
    assert solution.stats["n_steps"].tolist() == [4, 7]
    # Only the evaluation points that the failed solve reached hold values
    if with_t_eval:
        assert solution.stats["n_initialized"].tolist() == [2, 1]
        assert solution.ys[1, 1:].isnan().all()
    else:
        assert solution.stats["n_initialized"].tolist() == [1, 0]
        assert solution.ys[1].isnan().all()
    assert solution.ys[0].isfinite().all()


def test_rejected_steps_continue_at_same_place():
    y, _, problem = get_problem("sine", [[0.0, 1.0], [1.0, 2.0]])
    step_method = StubStepMethod(y, Status.SUCCESS.value)
    step_method.step = Mock(side_effect=step_method.step)
    accept = Mock(side_effect=[True, [True, False], [True, False], True, True])
    step_size_controller = StubStepSizeController(
        0.1, 0.5, accept, Status.SUCCESS.value
    )

    adjoint = AutoDiffAdjoint(step_method, step_size_controller)
    solution = adjoint.solve(problem)

    step_times = torch.stack([args[0][3] for args in step_method.step.call_args_list])
    expected_step_times = [
        [0.0, 1.0],
        [0.1, 1.1],
        [0.6, 1.1],
        [1.0, 1.1],
        [1.0, 1.6],
    ]
    assert step_times.numpy() == approx(np.array(expected_step_times))
    assert (solution.status == Status.SUCCESS.value).all()
    assert solution.stats["n_steps"].tolist() == [3, 5]
    assert solution.stats["n_accepted"].tolist() == [3, 3]
    assert solution.stats["n_initialized"].tolist() == [2, 2]
    assert (solution.ts == problem.t_eval).all()
    assert (solution.ys == y(problem.t_eval)).all()


def test_value_is_only_saved_when_step_is_accepted():
    y, _, problem = get_problem("sine", [[0.6]] * 3, t_start=[0.0] * 3, t_end=[1.0] * 3)
    f_eval = Mock(side_effect=[torch.tensor([[float(i)]] * 3) for i in range(3)])
    f_mock = lambda t: f_eval(t) if torch.all(t == 0.6) else y(t)
    f_idx_wrap = lambda t, *args: f_mock(t) if len(args) == 0 else f_mock(t)[args[0]]
    step_method = StubStepMethod(f_idx_wrap, Status.SUCCESS.value)
    accept = [[False, True, True], [False, True, True], [True, True, True]]
    dt = [[1.1, 0.0, 0.5], [1.1, 0.0, 0.0], [0.0] * 3]
    step_size_controller = StubStepSizeController(
        [1.1, 1.1, 0.55],
        Mock(side_effect=dt),
        Mock(side_effect=accept),
        Status.SUCCESS.value,
    )

    adjoint = AutoDiffAdjoint(step_method, step_size_controller)
    solution = adjoint.solve(problem)

    assert (solution.status == Status.SUCCESS.value).all()
    assert solution.stats["n_steps"].tolist() == [3, 1, 2]
    assert solution.stats["n_accepted"].tolist() == [1, 1, 2]
    assert solution.stats["n_initialized"].tolist() == [1, 1, 1]
    assert (solution.ts == problem.t_eval).all()
    assert (solution.ys == torch.tensor([[[2.0]], [[0.0]], [[1.0]]])).all()


def test_rejection_of_initial_step_does_not_skip_evaluation_at_t_start():
    y0 = torch.tensor([[1.3], [2.5]])
    y = lambda t, *args: y0[args[0]] if len(args) > 0 else y0
    f = lambda t, y: torch.tensor([[0.0], [0.0]])
    _, problem = create_ivp(f, y0, [[0.0], [0.0]], t_start=[0.0, 0.0], t_end=[1.0, 2.0])
    step_method = StubStepMethod(y, Status.SUCCESS.value)
    accept = [[False, False], True, True, True, True, True]
    step_size_controller = StubStepSizeController(
        0.6, 0.6, Mock(side_effect=accept), Status.SUCCESS.value
    )

    adjoint = AutoDiffAdjoint(step_method, step_size_controller)
    solution = adjoint.solve(problem)

    assert (solution.status == Status.SUCCESS.value).all()
    assert solution.stats["n_steps"].tolist() == [3, 5]
    assert solution.stats["n_accepted"].tolist() == [2, 4]
    assert solution.stats["n_initialized"].tolist() == [1, 1]
    assert (solution.ts == problem.t_eval).all()
    assert (solution.ys == y0[:, None]).all()


def test_failed_step_method_only_stops_its_own_solve():
    y, _, problem = get_problem("sine", [[0.0, 2.0], [2.0, 4.0]])
    # The failed instance reports success afterwards, but its failure must stick
    step_method = StubStepMethod(
        y,
        Mock(
            side_effect=chain(
                [Status.SUCCESS.value] * 3,
                [[Status.SUCCESS.value, Status.GENERAL_ERROR.value]],
                repeat(Status.SUCCESS.value),
            )
        ),
    )
    step_size_controller = StubStepSizeController(0.2, 0.2, True, Status.SUCCESS.value)

    adjoint = AutoDiffAdjoint(step_method, step_size_controller)
    solution = adjoint.solve(problem)

    assert solution.status.tolist() == [
        Status.SUCCESS.value,
        Status.GENERAL_ERROR.value,
    ]
    assert solution.stats["n_steps"].tolist() == [10, 4]
    assert solution.stats["n_accepted"].tolist() == [10, 4]
    assert solution.stats["n_initialized"].tolist() == [2, 1]
    assert solution.ys[0].numpy() == approx(y(problem.t_eval[0]).numpy())


def test_finished_solves_do_not_update_dt():
    # Here the time step for the second instance would normally grow with every step
    # because the error is tiny and we use an adaptive step size controller. However,
    # the second instance is finished after a single step, so dt should never change.
    y0 = torch.zeros((2, 1))
    f = lambda t, *args: y0[args[0]] if len(args) > 0 else y0
    f_err = lambda t: torch.tensor([[0.9], [1e-10]])
    step_method = StubStepMethod(f, Status.SUCCESS.value, error=f_err)
    step = Mock(side_effect=step_method.step)
    step_method.step = step
    term, problem = create_ivp(f, f(0.0), [[0.0, 5.0], [0.0, 0.9]])
    adjoint = AutoDiffAdjoint(
        step_method,
        IntegralController(atol=1.0, rtol=0.0, term=term),
    )
    solution = adjoint.solve(problem, dt0=torch.ones(2))

    assert solution.status.tolist() == [Status.SUCCESS.value, Status.SUCCESS.value]
    dts = torch.stack([args[0][2] for args in step.call_args_list])
    assert (dts[:, 1] < 1.1).all()


def test_solution_is_only_evaluated_inside_of_integration_range():
    t_eval = torch.tensor(
        [
            # Long running case
            [0.1, 1.0],
            # Case where just adding dt would go out of bounds
            [1.0, 2.0],
            # Integration in the negative direction
            [1.0, 0.95],
        ]
    )
    t_start, t_end = t_eval.T
    y, term, problem = get_problem("sine", t_eval)
    term.vf = Mock(side_effect=term.vf)
    step_method = Dopri5(term=term)
    dt = [0.1, 0.4, -0.02]
    step_size_controller = StubStepSizeController(
        dt, dt, True, [Status.SUCCESS.value] * len(t_eval)
    )

    solution = AutoDiffAdjoint(step_method, step_size_controller).solve(problem)
    eval_times = torch.stack([args[0][0] for args in term.vf.call_args_list])

    t_min, t_max = torch.minimum(t_start, t_end), torch.maximum(t_start, t_end)
    assert (eval_times >= t_min).all()
    assert (eval_times <= t_max).all()

    assert solution.status.tolist() == [Status.SUCCESS.value] * len(t_eval)
    assert solution.ts.tolist() == problem.t_eval.tolist()


def test_failed_adapt_step_size_only_stops_its_own_solve():
    y, _, problem = get_problem("sine", [[0.0, 2.0], [2.0, 4.0]])
    step_method = StubStepMethod(y, Status.SUCCESS.value)
    step_size_controller = StubStepSizeController(
        0.2,
        0.2,
        True,
        Mock(
            side_effect=chain(
                [Status.SUCCESS.value] * 5,
                [[Status.GENERAL_ERROR.value, Status.SUCCESS.value]],
                repeat(Status.SUCCESS.value),
            )
        ),
    )

    adjoint = AutoDiffAdjoint(step_method, step_size_controller)
    solution = adjoint.solve(problem)

    assert solution.status.tolist() == [
        Status.GENERAL_ERROR.value,
        Status.SUCCESS.value,
    ]
    assert solution.stats["n_steps"].tolist() == [6, 10]
    assert solution.stats["n_accepted"].tolist() == [6, 10]
    assert solution.stats["n_initialized"].tolist() == [1, 2]
    assert solution.ys[1].numpy() == approx(y(problem.t_eval[1]).numpy())


def test_zero_length_intervals_are_solved_without_steps():
    # The components report errors for the zero-length instance, but should be ignored
    y, _, _ = get_problem("sine", [[1.0]])
    y0 = torch.full((2, 1), 42.0)
    _, problem = create_ivp(None, y0, [[1.0, 1.5, 2.0], [1.0, 1.0, 1.0]])
    error = [Status.SUCCESS.value, Status.GENERAL_ERROR.value]
    step_method = StubStepMethod(y, error)
    step_size_controller = StubStepSizeController(0.25, 0.25, True, error)

    solution = AutoDiffAdjoint(step_method, step_size_controller).solve(problem)

    assert solution.status.tolist() == [Status.SUCCESS.value] * 2
    assert solution.stats["n_steps"].tolist() == [4, 0]
    assert solution.stats["n_initialized"].tolist() == [3, 3]
    assert (solution.ys[1] == y0[1]).all()


def test_finished_solves_keep_their_termination_status_while_idling():
    y, _, problem = get_problem("sine", [[0.0, 1.0], [0.0, 2.0]])

    # The first instance finishes after 4 steps, then idles and receives errors,
    # which must be ignored
    def idle_errors():
        return Mock(
            side_effect=chain(
                [Status.SUCCESS.value] * 4,
                repeat([Status.GENERAL_ERROR.value, Status.SUCCESS.value]),
            )
        )

    step_method = StubStepMethod(y, idle_errors())
    step_size_controller = StubStepSizeController(0.25, 0.25, True, idle_errors())

    solution = AutoDiffAdjoint(step_method, step_size_controller).solve(problem)

    assert solution.status.tolist() == [Status.SUCCESS.value] * 2
    assert solution.stats["n_steps"].tolist() == [4, 8]
    assert solution.stats["n_initialized"].tolist() == [2, 2]


def test_inverting_time_inverts_dynamics():
    y, term, problem = get_problem("sine", [[0.3, 2.0], [1.5, 6.3]])
    step_method = Dopri5(term)
    step_size_controller = IntegralController(1e-8, 1e-8, term=term)
    adjoint = AutoDiffAdjoint(step_method, step_size_controller)
    solution = adjoint.solve(problem)

    problem_inv = InitialValueProblem(
        solution.ys[:, -1],
        t_start=problem.t_end,
        t_end=problem.t_start,
        t_eval=torch.flip(problem.t_eval, dims=(1,)),
    )
    solution_inv = adjoint.solve(problem_inv)

    assert solution.status.tolist() == [
        Status.SUCCESS.value,
        Status.SUCCESS.value,
    ]
    assert solution_inv.status.tolist() == [
        Status.SUCCESS.value,
        Status.SUCCESS.value,
    ]
    assert solution_inv.ys[:, -1].numpy() == approx(
        problem.y0.numpy(), abs=1e-4, rel=1e-4
    )


@pytest.mark.parametrize(
    "controller",
    [
        PIDController(atol=1e-5, rtol=1e-5, pcoeff=0.0, icoeff=1.0, dcoeff=0.0),
        IntegralController(atol=1e-5, rtol=1e-5),
    ],
)
def test_solving_in_opposite_directions_at_the_same_time(controller):
    term, problem = create_ivp(
        lambda t, y: 2 * torch.ones_like(y),
        y0=[[1.0], [9.0]],
        t_eval=[[0.0, 3.0, 5.0], [2.0, 0.5, -8.0]],
    )
    step_method = Dopri5()
    adjoint = AutoDiffAdjoint(step_method, controller)
    solution = adjoint.solve(problem, term=term)

    expected = [[1.0, 7.0, 11.0], [9.0, 6.0, -11.0]]
    assert solution.ys.squeeze(dim=-1).numpy() == approx(np.array(expected))


class LinearDynamics(nn.Module):
    def __init__(self, A):
        super().__init__()

        self.register_parameter("A", A)

    def forward(self, t, y):
        return y @ self.A


@pytest.mark.parametrize("adjoint", [BacksolveAdjoint, JointBacksolveAdjoint])
@pytest.mark.parametrize(["dt0", "bw_dt0"], [(0.1, None), (0.2, -0.5)])
def test_backsolve_adjoint_with_fixed_step_controller(adjoint, dt0, bw_dt0):
    y0 = torch.arange(6, dtype=torch.float).reshape((2, 3))
    term = ODETerm(LinearDynamics(nn.Parameter(torch.arange(9).reshape((3, 3)) / 8)))
    if adjoint is JointBacksolveAdjoint:
        # JointBacksolveAdjoint requires all instances to share their times
        t_eval = torch.tensor([[0.0, 1.77, 3.0], [0.0, 1.77, 3.0]])
    else:
        t_eval = torch.tensor([[0.0, 1.77, 3.0], [2.0, 3.5, 6.0]])
    problem = InitialValueProblem(
        y0, t_start=t_eval[:, 0], t_end=t_eval[:, -1], t_eval=t_eval
    )
    adjoint = adjoint(term, Dopri5(), FixedStepController())

    dt0 = torch.full((2,), dt0) if dt0 is not None else None
    bw_dt0 = torch.full((2,), bw_dt0) if bw_dt0 is not None else None

    solution = adjoint.solve(problem, term=term, dt0=dt0, backward_dt0=bw_dt0)

    # Test backward as well
    solution.ys.mean().backward()


@pytest.mark.parametrize("adjoint", ["autodiff", "backsolve", "joint-backsolve"])
def test_gradients_with_t_eval(adjoint):
    def f(y0, params):
        term = ODETerm(LinearDynamics(params))
        if adjoint == "joint-backsolve":
            # JointBacksolveAdjoint requires all instances to share their times
            t_eval = A.new_tensor([[0.0, 1.77, 3.0], [0.0, 1.77, 3.0]])
        else:
            t_eval = A.new_tensor([[0.0, 1.77, 3.0], [2.0, 3.5, 6.0]])
        problem = InitialValueProblem(y0, t_eval=t_eval)
        step_method = Dopri5()
        step_size_controller = PIDController(1e-6, 0.0, 0.3, 0.6, 0.0)
        if adjoint == "autodiff":
            adjoint_ = AutoDiffAdjoint(step_method, step_size_controller)
        elif adjoint == "backsolve":
            adjoint_ = BacksolveAdjoint(term, step_method, step_size_controller)
        elif adjoint == "joint-backsolve":
            adjoint_ = JointBacksolveAdjoint(term, step_method, step_size_controller)
        solution = adjoint_.solve(problem, term=term)

        return solution.ys.mean()

    # I tried a few random matrices and with this one it is reasonably fast and also has
    # a few rejected steps
    y0 = torch.tensor(
        [[0.33, 1.2, -0.4], [0.55, -0.8, 1.23]], dtype=torch.double, requires_grad=True
    )
    A = nn.Parameter(
        torch.tensor(
            [
                [-1.4534, -0.3726, -0.7916],
                [-1.0553, 0.9511, 0.1316],
                [-1.8320, -0.7707, -1.0867],
            ],
            dtype=torch.double,
            requires_grad=True,
        )
    )

    assert torch.autograd.gradcheck(f, (y0, A))


@pytest.mark.parametrize("adjoint", ["autodiff", "backsolve", "joint-backsolve"])
def test_gradients_without_t_eval(adjoint):
    def f(y0, params):
        term = ODETerm(LinearDynamics(params))
        if adjoint == "joint-backsolve":
            # JointBacksolveAdjoint requires all instances to share their times
            t_start = A.new_tensor([0.0, 0.0])
            t_end = A.new_tensor([3.0, 3.0])
        else:
            t_start = A.new_tensor([0.0, 2.0])
            t_end = A.new_tensor([3.0, 6.0])
        problem = InitialValueProblem(y0, t_start=t_start, t_end=t_end, t_eval=None)
        step_method = Dopri5()
        step_size_controller = PIDController(1e-6, 0.0, 0.3, 0.6, 0.0)
        if adjoint == "autodiff":
            adjoint_ = AutoDiffAdjoint(
                step_method,
                step_size_controller,
                # Curiously, this test only passes if we take the gradients through the
                # time steps into account
                backprop_through_step_size_control=True,
            )
        elif adjoint == "backsolve":
            adjoint_ = BacksolveAdjoint(term, step_method, step_size_controller)
        elif adjoint == "joint-backsolve":
            adjoint_ = JointBacksolveAdjoint(term, step_method, step_size_controller)
        solution = adjoint_.solve(problem, term=term)

        return solution.ys.mean()

    # I tried a few random matrices and with this one it is reasonably fast and also has
    # a few rejected steps
    y0 = torch.tensor(
        [[0.33, 1.2, -0.4], [0.55, -0.8, 1.23]], dtype=torch.double, requires_grad=True
    )
    A = nn.Parameter(
        torch.tensor(
            [
                [-1.4534, -0.3726, -0.7916],
                [-1.0553, 0.9511, 0.1316],
                [-1.8320, -0.7707, -1.0867],
            ],
            dtype=torch.double,
            requires_grad=True,
        )
    )

    if adjoint == "autodiff":
        atol = 1e-5
    elif adjoint == "backsolve":
        # BacksolveAdjoint has no equivalent of backprop_through_step_size_control for
        # now, so we accept a somewhat larger error in the gradient.
        atol = 1e-2
    elif adjoint == "joint-backsolve":
        # JointBacksolveAdjoint has no equivalent of backprop_through_step_size_control
        # for now, so we accept a somewhat larger error in the gradient.
        atol = 1e-2

    assert torch.autograd.gradcheck(f, (y0, A), atol=atol)


@pytest.mark.parametrize(
    ["adjoint", "n_eval"],
    [(BacksolveAdjoint, 1), (BacksolveAdjoint, 2), (JointBacksolveAdjoint, 2)],
)
@pytest.mark.parametrize("direction", [1.0, -1.0])
def test_backsolve_gradients_before_first_evaluation(adjoint, n_eval, direction):
    y0 = torch.tensor(
        [[1.0], [2.0], [3.0], [4.0]], dtype=torch.double, requires_grad=True
    )
    A = nn.Parameter(torch.tensor([[0.3]], dtype=torch.double))
    term = ODETerm(LinearDynamics(A))
    if adjoint is JointBacksolveAdjoint:
        t_start = y0.new_zeros(4)
        signs = y0.new_full((4,), direction)
        fractions = y0.new_tensor([[0.3, 0.8]]).expand(4, -1)
    else:
        t_start = y0.new_tensor([0.0, 0.0, 2.0, 2.0])
        signs = direction * y0.new_tensor([1.0, 1.0, -1.0, -1.0])
        # Aligned and interior observations share the same solve. The aligned
        # members must not acquire NaNs from a zero-length backward segment.
        fractions = y0.new_tensor([[0.0, 0.8], [0.3, 0.8]]).repeat(2, 1)
    t_eval = t_start[:, None] + signs[:, None] * fractions[:, :n_eval]
    problem = InitialValueProblem(y0, t_start, t_start + signs, t_eval)
    solver = adjoint(term, Dopri5(), IntegralController(1e-10, 1e-10))
    solution = solver.solve(problem)
    weights = y0.new_tensor([0.7, -0.2])[:n_eval]
    grad_y0, grad_A = torch.autograd.grad(
        (solution.ys[:, :, 0] * weights).sum(), (y0, A)
    )

    elapsed = t_eval - t_start[:, None]
    factor = torch.exp(A.detach() * elapsed)
    expected_values = y0.detach()[:, None, :] * factor[:, :, None]
    expected_grad_y0 = (weights * factor).sum(dim=1, keepdim=True)
    expected_grad_A = (weights * y0.detach() * elapsed * factor).sum().reshape(1, 1)
    assert (solution.status == Status.SUCCESS.value).all()
    torch.testing.assert_close(solution.ys, expected_values, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(grad_y0, expected_grad_y0, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(grad_A, expected_grad_A, atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("adjoint", [BacksolveAdjoint, JointBacksolveAdjoint])
@pytest.mark.parametrize("times", ["t_eval", "t_eval_after_t_start", "t_end"])
def test_backsolve_gradients_with_respect_to_times(adjoint, times):
    A = nn.Parameter(torch.tensor([[0.5]], dtype=torch.double))
    solver = adjoint(
        ODETerm(LinearDynamics(A)), Dopri5(), IntegralController(1e-10, 1e-10)
    )
    # JointBacksolveAdjoint requires shared times, so expand them from a single
    # row
    n_rows = 1 if adjoint is JointBacksolveAdjoint else 2
    t_start_leaf = torch.tensor(
        [-0.2, -1.0][:n_rows], dtype=torch.double, requires_grad=True
    )
    t_eval_leaf = torch.tensor(
        [[0.3, 0.8, 1.5], [-0.5, 0.0, 2.0]][:n_rows],
        dtype=torch.double,
        requires_grad=True,
    )
    t_end_leaf = torch.tensor(
        [2.0, 2.5][:n_rows], dtype=torch.double, requires_grad=True
    )
    t_start, t_end = t_start_leaf.expand(2), t_end_leaf.expand(2)
    t_eval = t_eval_leaf.expand(2, -1)
    y0 = torch.tensor([[1.0], [2.0]], dtype=torch.double)
    # Test various combinations of time settings
    if times == "t_eval":
        problem = InitialValueProblem(y0, t_eval=t_eval)
    elif times == "t_eval_after_t_start":
        problem = InitialValueProblem(y0, t_start, t_end, t_eval)
    else:
        problem = InitialValueProblem(y0, t_start, t_end)

    # Use ts in the loss to check that gradients on `solution.ts` are passed
    # through correctly
    def loss(ts, ys):
        weights = y0.new_tensor([0.7, -0.2, 0.4])[: ys.shape[1]]
        return (ys[..., 0] * weights).sum() + 0.3 * ts.sum()

    solution = solver.solve(problem)
    grads = torch.autograd.grad(
        loss(solution.ts, solution.ys),
        (t_start_leaf, t_end_leaf, t_eval_leaf),
        materialize_grads=True,
    )

    # Differentiate the same loss through the exact solution y0 * exp(A * elapsed)
    eval_times = problem.t_end[:, None] if problem.t_eval is None else problem.t_eval
    elapsed = eval_times - problem.t_start[:, None]
    exact_ys = y0[:, None] * torch.exp(A.detach() * elapsed[..., None])
    expected = torch.autograd.grad(
        loss(eval_times, exact_ys),
        (t_start_leaf, t_end_leaf, t_eval_leaf),
        materialize_grads=True,
    )
    for grad, expected_grad in zip(grads, expected, strict=True):
        torch.testing.assert_close(grad, expected_grad, atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("adjoint", [BacksolveAdjoint, JointBacksolveAdjoint])
def test_backsolve_time_gradients_for_complex_states(adjoint):
    # y' = i y with y(t_start) = 1 has imaginary part sin(t - t_start).
    A = nn.Parameter(torch.tensor([[1j]], dtype=torch.complex128))
    solver = adjoint(
        ODETerm(LinearDynamics(A)), Dopri5(), IntegralController(1e-10, 1e-10)
    )
    y0 = torch.ones((1, 1), dtype=torch.complex128)
    t_start = torch.tensor([0.0], dtype=torch.double, requires_grad=True)
    t_eval = torch.tensor([[0.25, 0.5]], dtype=torch.double, requires_grad=True)
    problem = InitialValueProblem(y0, t_start=t_start, t_eval=t_eval)

    solution = solver.solve(problem)
    grad_start, grad_eval = torch.autograd.grad(
        solution.ys.imag.sum(), (t_start, t_eval)
    )

    expected = torch.cos(t_eval - t_start[:, None])
    torch.testing.assert_close(grad_eval, expected, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(grad_start, -expected.sum(dim=1), atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("adjoint", [BacksolveAdjoint, JointBacksolveAdjoint])
def test_backsolve_rejects_args_that_require_gradients(adjoint):
    A = nn.Parameter(torch.tensor([[0.5]]))
    solver = adjoint(
        ODETerm(LinearDynamics(A), with_args=True),
        Dopri5(),
        IntegralController(1e-6, 1e-6),
    )
    problem = InitialValueProblem(torch.ones((2, 1)), torch.zeros(2), torch.ones(2))
    args = {"scale": torch.ones(2, requires_grad=True)}

    with pytest.raises(NotImplementedError, match="args"):
        solver.solve(problem, args=args)


@pytest.mark.parametrize(
    "adjoint", [AutoDiffAdjoint, BacksolveAdjoint, JointBacksolveAdjoint]
)
@pytest.mark.parametrize("with_t_eval", [False, True])
def test_solution_has_outputs_for_every_instance(adjoint, with_t_eval):
    term = ODETerm(LinearDynamics(nn.Parameter(torch.tensor([[-0.5]]))))
    if adjoint is AutoDiffAdjoint:
        solver = AutoDiffAdjoint(Dopri5(), IntegralController(1e-6, 1e-6))
    else:
        solver = adjoint(term, Dopri5(), IntegralController(1e-6, 1e-6))
    # Share the times across instances, because JointBacksolveAdjoint requires it
    t_eval = torch.tensor([[0.0, 0.5, 1.0]]).expand(3, -1) if with_t_eval else None
    y0 = torch.ones((3, 1), requires_grad=True)
    problem = InitialValueProblem(y0, torch.zeros(3), torch.ones(3), t_eval)
    solution = solver.solve(problem, term=term)
    # The backsolve adjoints add the stats of their backward solves
    solution.ys.sum().backward()

    n_eval = 3 if with_t_eval else 1
    assert solution.ts.shape == (3, n_eval)
    assert solution.ys.shape == (3, n_eval, 1)
    assert solution.status.shape == (3,)
    keys = ["n_f_evals", "n_steps", "n_accepted", "n_initialized"]
    for key in keys:
        assert solution.stats[key].shape == (3,)
    for stats in solution.stats.get("backsolve", []):
        for key in keys + ["status"]:
            assert stats[key].shape == (3,)


class AffineDynamics(nn.Module):
    def __init__(self, A, b):
        super().__init__()

        self.A = A
        self.b = b

    def forward(self, t, y):
        return y @ self.A + self.b


@pytest.mark.parametrize("adjoint", [BacksolveAdjoint, JointBacksolveAdjoint])
@pytest.mark.parametrize("A_frozen", [False, True])
@pytest.mark.parametrize("b_frozen", [False, True])
def test_backsolve_gradients_with_frozen_parameters(adjoint, A_frozen, b_frozen):
    # A is registered before b, so skipping a frozen A must not shift b's gradient
    A = nn.Parameter(
        torch.tensor([[-0.5]], dtype=torch.double), requires_grad=not A_frozen
    )
    b = nn.Parameter(
        torch.tensor([0.3], dtype=torch.double), requires_grad=not b_frozen
    )
    solver = adjoint(
        ODETerm(AffineDynamics(A, b)), Dopri5(), IntegralController(1e-10, 1e-10)
    )
    y0 = torch.tensor([[1.0], [2.0]], dtype=torch.double, requires_grad=True)
    problem = InitialValueProblem(y0, y0.new_zeros(2), y0.new_ones(2))
    solution = solver.solve(problem)
    inputs = [y0] + [p for p in (A, b) if p.requires_grad]
    grads = torch.autograd.grad(solution.ys.sum(), inputs)

    # Differentiate the exact solution y(1) = (y0 + b / a) * exp(a) - b / a
    a = A[0, 0]
    expected = torch.autograd.grad(((y0 + b / a) * a.exp() - b / a).sum(), inputs)
    for grad, expected_grad in zip(grads, expected, strict=True):
        torch.testing.assert_close(grad, expected_grad, atol=1e-7, rtol=1e-7)


class BatchIndexingDynamics(nn.Module):
    def __init__(self, a):
        super().__init__()

        self.a = a

    def forward(self, t, y, rate=None):
        # Index the batch dimension of t and the per-instance args
        dy = self.a * t[:, None] * y
        return dy if rate is None else rate[:, None] * dy


@pytest.mark.parametrize("with_args", [False, True])
def test_backsolve_backward_passes_batched_inputs_to_dynamics(with_args):
    a = nn.Parameter(torch.tensor(0.5, dtype=torch.double))
    term = ODETerm(BatchIndexingDynamics(a), with_args=with_args)
    solver = BacksolveAdjoint(
        term,
        Dopri5(),
        IntegralController(1e-10, 1e-10),
        vmap_args_dims=0 if with_args else None,
    )
    y0 = torch.tensor([[1.0], [2.0]], dtype=torch.double, requires_grad=True)
    rate = y0.new_tensor([1.0, 3.0])
    problem = InitialValueProblem(y0, y0.new_zeros(2), y0.new_ones(2))
    solution = solver.solve(problem, args=rate if with_args else None)
    grads = torch.autograd.grad(solution.ys.sum(), (y0, a))

    # Differentiate the exact solution y(1) = y0 * exp(a * rate / 2)
    rate = rate if with_args else torch.ones_like(rate)
    exact = (y0 * torch.exp(a * rate[:, None] / 2)).sum()
    expected = torch.autograd.grad(exact, (y0, a))
    for grad, expected_grad in zip(grads, expected, strict=True):
        torch.testing.assert_close(grad, expected_grad, atol=1e-7, rtol=1e-7)


class CountingDynamics(nn.Module):
    def __init__(self, A):
        super().__init__()

        self.A = A
        self.n_calls = 0

    def forward(self, t, y):
        self.n_calls += 1
        return y @ self.A


@pytest.mark.parametrize(
    "adjoint", [AutoDiffAdjoint, BacksolveAdjoint, JointBacksolveAdjoint]
)
def test_counts_function_evaluations(adjoint):
    dynamics = CountingDynamics(nn.Parameter(torch.tensor([[-0.5]])))
    term = ODETerm(dynamics)
    if adjoint is AutoDiffAdjoint:
        solver = AutoDiffAdjoint(Dopri5(), IntegralController(1e-6, 1e-6))
    else:
        solver = adjoint(term, Dopri5(), IntegralController(1e-6, 1e-6))
    y0 = torch.ones((2, 1), requires_grad=True)
    problem = InitialValueProblem(y0, torch.zeros(2), torch.ones(2))
    solution = solver.solve(problem, term=term)
    n_forward_calls = dynamics.n_calls
    solution.ys.sum().backward()
    n_backward_calls = dynamics.n_calls - n_forward_calls

    # Every evaluation of f covers the whole batch. In the backward pass of
    # BacksolveAdjoint, vmap evaluates f once per call of the augmented dynamics.
    assert solution.stats["n_f_evals"].tolist() == [n_forward_calls] * 2
    if adjoint is not AutoDiffAdjoint:
        (backward_stats,) = solution.stats["backsolve"]
        assert backward_stats["n_f_evals"].tolist() == [n_backward_calls] * 2


class StiffeningDynamics(nn.Module):
    def __init__(self, A):
        super().__init__()

        self.A = A
        self.stiff = False

    def forward(self, t, y):
        dy = y @ self.A
        if self.stiff:
            dy = torch.where(y < 0, 1e3 * dy, dy)
        return dy


@pytest.mark.parametrize("with_t_eval", [False, True])
@pytest.mark.parametrize("adjoint", [BacksolveAdjoint, JointBacksolveAdjoint])
def test_failed_backward_solves_give_nan_gradients(adjoint, with_t_eval):
    dynamics = StiffeningDynamics(nn.Parameter(torch.tensor([[-0.5]])))
    term = ODETerm(dynamics)
    controller = IntegralController(1e-6, 1e-6, dt_min=1e-2)
    solver = adjoint(term, Dopri5(), controller)
    y0 = torch.tensor([[-1.0], [1.0]], requires_grad=True)
    t_eval = None
    if with_t_eval:
        t_eval = torch.tensor([[0.0, 0.5, 1.0]]).expand(2, -1)
    problem = InitialValueProblem(y0, torch.zeros(2), torch.ones(2), t_eval)
    solution = solver.solve(problem)

    # Only the first instance becomes too stiff for dt_min in the backward solve
    dynamics.stiff = True
    solution.ys.sum().backward()

    # With t_eval, the backward solves of the earlier segments continue from
    # the NaN state of the failed one
    backward_stats, *later_stats = solution.stats["backsolve"]
    assert len(later_stats) == (1 if with_t_eval else 0)
    for stats in later_stats:
        assert stats["status"][0] == Status.INFINITE_NORM.value
    if adjoint is BacksolveAdjoint:
        assert backward_stats["status"].tolist() == [
            Status.REACHED_DT_MIN.value,
            Status.SUCCESS.value,
        ]
        assert y0.grad[0].isnan().all()
        assert y0.grad[1].isfinite().all()
    else:
        # The joint system fails as a whole
        expected_status = [Status.REACHED_DT_MIN.value] * 2
        assert backward_stats["status"].tolist() == expected_status
        assert y0.grad.isnan().all()
    # The parameter gradients sum over all instances
    assert dynamics.A.grad.isnan().all()
