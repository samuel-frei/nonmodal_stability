"""The nonlinear optimiser, on a small model with the same structure as the MHD one.

The model is a backward-Euler step `M u + dt (K u + c u*(D u) - f) = M u_prev`
with a non-normal `K`, a quadratic nonlinearity, forcing that makes the
equilibrium drift, and two frozen "boundary" rows. Every claim is checked against
an independent computation: finite differences for the adjoint, the model's own
linear advance for the linear optimal, a dense SVD for the converged gain.
"""

from typing import Any

import numpy as np
import pytest
import scipy.linalg
from numpy.typing import NDArray
from scipy import sparse

from nonmodal.optimal import (
  AdvanceFailed,
  EnergyGrowth,
  discrete_adjoint,
  linear_optimal,
  maximise,
  state_floor,
  subspace_basis,
)

N = 14
FROZEN = (0, 7)
DT = 0.05


class QuadraticModel:
  """`F_dt(u) = M u + dt (K u + c u*(D u) - f)`, frozen rows held at their value."""

  def __init__(self, coupling: float, forcing: float, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    self.size = N
    a = rng.standard_normal((N, N))
    self.mass = np.eye(N) + 0.1 * (a @ a.T) / N
    # Stable, strongly non-normal: decaying diagonal plus a large strictly-upper part.
    self.stiff = np.diag(np.linspace(0.2, 1.5, N)) + np.triu(2.0 * rng.standard_normal((N, N)), 1)
    self.deriv = np.roll(np.eye(N), 1, axis=1) - np.roll(np.eye(N), -1, axis=1)
    self.coupling = coupling
    self.forcing = forcing * rng.standard_normal(N)
    self.free = np.setdiff1d(np.arange(N), FROZEN)
    self._mass_jac = self._with_frozen(self.mass)

  def _with_frozen(self, matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    out = matrix.copy()
    for i in FROZEN:
      out[i] = 0.0
      out[i, i] = 1.0
    return out

  def residual(self, u: NDArray[np.float64], dt: float) -> NDArray[np.float64]:
    r = self.mass @ u + dt * (self.stiff @ u + self.coupling * u * (self.deriv @ u) - self.forcing)
    r[list(FROZEN)] = u[list(FROZEN)]
    return r

  def jacobian(self, u: NDArray[np.float64], dt: float) -> NDArray[np.float64]:
    nonlinear = np.diag(self.deriv @ u) + np.diag(u) @ self.deriv
    return self._with_frozen(self.mass + dt * (self.stiff + self.coupling * nonlinear))

  def advance(self, u0: NDArray[np.float64], nsteps: int) -> NDArray[np.float64]:
    states = [np.asarray(u0, dtype=np.float64)]
    for _ in range(nsteps):
      rhs = self.residual(states[-1], 0.0)
      u = states[-1].copy()
      for _ in range(50):
        delta = np.linalg.solve(self.jacobian(u, DT), self.residual(u, DT) - rhs)
        u -= delta
        if np.linalg.norm(delta) < 1e-14 * (1.0 + np.linalg.norm(u)):
          break
      states.append(u)
    return np.array(states)

  def step_jacobian(self, u: NDArray[np.float64]) -> Any:
    return sparse.csr_array(self.jacobian(u, DT))

  def mass_jacobian(self) -> Any:
    return sparse.csr_array(self._mass_jac)


def _norm_factor(kept: NDArray[np.int64]) -> NDArray[np.float64]:
  rng = np.random.default_rng(7)
  a = rng.standard_normal((kept.size, kept.size))
  spd = np.eye(kept.size) + 0.2 * a @ a.T / kept.size
  return np.asarray(scipy.linalg.cholesky(spd), dtype=np.float64)


def _setup(coupling: float, forcing: float, amplitude: float, nsteps: int = 12):
  model = QuadraticModel(coupling, forcing)
  kept = model.free
  factor = _norm_factor(kept)
  norm = factor.T @ factor
  basis = scipy.linalg.solve_triangular(factor, np.eye(kept.size))
  equilibrium = np.linspace(-0.3, 0.4, N)
  objective = EnergyGrowth(model, equilibrium, nsteps, kept, norm, basis, amplitude,
                           log=lambda _: None)
  return model, kept, factor, objective


def _generator(model: QuadraticModel, kept: NDArray[np.int64], factor: NDArray[np.float64]):
  """`B = R L R^-1` on the free rows, `L = -M^-1 K` (linear part, frozen rows fixed at 0)."""
  mass = model.mass[np.ix_(kept, kept)]
  stiff = model.stiff[np.ix_(kept, kept)]
  generator = -np.linalg.solve(mass, stiff)
  return factor @ generator @ np.linalg.inv(factor)


def test_adjoint_gradient_matches_finite_differences() -> None:
  _, _, _, objective = _setup(coupling=0.8, forcing=0.5, amplitude=0.5)
  rng = np.random.default_rng(3)
  a = rng.standard_normal(objective.dimension)
  a *= objective.amplitude / np.linalg.norm(a)
  grad = objective.gradient(objective.evaluate(a))
  for _ in range(3):
    d = rng.standard_normal(objective.dimension)
    h = 1e-6
    fd = (objective.evaluate(a + h * d).gain - objective.evaluate(a - h * d).gain) / (2 * h)
    assert grad @ d == pytest.approx(fd, rel=1e-6)


def test_discrete_adjoint_is_the_transpose_of_the_tangent_map() -> None:
  model = QuadraticModel(coupling=0.8, forcing=0.5)
  traj = model.advance(np.linspace(-0.3, 0.4, N), 6)
  rng = np.random.default_rng(4)
  lam_n = rng.standard_normal(N)
  v = rng.standard_normal(N)
  # Tangent: J_n du_n = M du_{n-1}.
  tangent = v.copy()
  for n in range(1, traj.shape[0]):
    tangent = np.linalg.solve(model.jacobian(traj[n], DT), model._mass_jac @ tangent)
  assert discrete_adjoint(model, traj, lam_n) @ v == pytest.approx(lam_n @ tangent, rel=1e-12)


def test_linear_optimal_matches_the_models_own_linear_advance() -> None:
  model, kept, factor, objective = _setup(coupling=0.0, forcing=0.0, amplitude=1.0)
  schur_t, schur_z = scipy.linalg.schur(_generator(model, kept, factor).astype(complex))
  q, x = subspace_basis(schur_z, lambda m: scipy.linalg.solve_triangular(factor, m))
  lin = linear_optimal(schur_t, schur_z, q, DT, objective.nsteps)
  objective.basis = x
  run = objective.evaluate(lin.control)
  assert run.gain == pytest.approx(lin.gain, rel=1e-10)
  np.testing.assert_allclose(run.gain_curve, lin.gain_curve, rtol=1e-10)
  # And it is the optimum: the dense SVD of the full step propagator in the norm.
  step = np.linalg.solve(model.mass[np.ix_(kept, kept)] + DT * model.stiff[np.ix_(kept, kept)],
                         model.mass[np.ix_(kept, kept)])
  prop = factor @ np.linalg.matrix_power(step, objective.nsteps) @ np.linalg.inv(factor)
  assert lin.gain == pytest.approx(np.linalg.norm(prop, 2) ** 2, rel=1e-10)
  assert lin.gain > 1.5  # transient growth, despite a stable operator


def test_restricted_subspace_is_invariant_and_its_optimum_is_exact() -> None:
  model, kept, factor, objective = _setup(coupling=0.0, forcing=0.0, amplitude=1.0)
  schur_t, schur_z, sdim = scipy.linalg.schur(
    _generator(model, kept, factor).astype(complex), sort=lambda z: z.real > -0.9)
  assert 2 <= sdim < kept.size
  t11, z1 = schur_t[:sdim, :sdim], schur_z[:, :sdim]
  q, x = subspace_basis(z1, lambda m: scipy.linalg.solve_triangular(factor, m))
  assert np.allclose(x.T @ (factor.T @ factor) @ x, np.eye(sdim))
  lin = linear_optimal(t11, z1, q, DT, objective.nsteps)
  objective.basis = x
  assert objective.evaluate(lin.control).gain == pytest.approx(lin.gain, rel=1e-10)


def test_small_amplitude_ascent_finds_the_linear_optimum() -> None:
  model, kept, factor, objective = _setup(coupling=0.8, forcing=0.0, amplitude=1e-6)
  schur_t, schur_z = scipy.linalg.schur(_generator(model, kept, factor).astype(complex))
  q, x = subspace_basis(schur_z, lambda m: scipy.linalg.solve_triangular(factor, m))
  lin = linear_optimal(schur_t, schur_z, q, DT, objective.nsteps)
  objective.basis = x
  # Equilibrium must be steady for the linear limit to be the generator's: use 0.
  objective.equilibrium = np.zeros(N)
  objective.baseline = model.advance(np.zeros(N), objective.nsteps)[:, kept]
  start = np.random.default_rng(5).standard_normal(objective.dimension)
  result = maximise(objective, start, max_iterations=200, tolerance=1e-6,
                    initial_angle=0.3, log=lambda _: None)
  assert result.converged
  assert result.best.gain == pytest.approx(lin.gain, rel=1e-5)


def test_finite_amplitude_ascent_improves_on_the_linear_optimum() -> None:
  model, kept, factor, objective = _setup(coupling=0.8, forcing=0.5, amplitude=0.8)
  schur_t, schur_z = scipy.linalg.schur(_generator(model, kept, factor).astype(complex))
  q, x = subspace_basis(schur_z, lambda m: scipy.linalg.solve_triangular(factor, m))
  objective.basis = x
  lin = linear_optimal(schur_t, schur_z, q, DT, objective.nsteps)
  result = maximise(objective, lin.control, max_iterations=100, tolerance=1e-5,
                    initial_angle=0.1, log=lambda _: None)
  gains = [result.start.gain] + [h.gain for h in result.history]
  assert all(b >= a for a, b in zip(gains, gains[1:], strict=False))
  assert result.best.gain > 1.01 * result.start.gain
  assert result.converged
  # A stationary point: the gradient is parallel to the control.
  grad = objective.gradient(result.best)
  cos = grad @ result.best.control / (np.linalg.norm(grad) * np.linalg.norm(result.best.control))
  assert cos == pytest.approx(1.0, abs=1e-8)


def test_a_split_conjugate_pair_has_no_real_basis() -> None:
  z = np.linalg.qr(np.random.default_rng(0).standard_normal((6, 2))
                   + 1j * np.random.default_rng(1).standard_normal((6, 2)))[0][:, :1]
  with pytest.raises(ValueError, match='conjugate-closed'):
    subspace_basis(z, lambda m: m)


class _FailsFarFromStart(QuadraticModel):
  """Fails to advance from any state far from where the search started."""

  limit = np.inf
  origin = np.zeros(N)

  def advance(self, u0: NDArray[np.float64], nsteps: int) -> NDArray[np.float64]:
    if np.linalg.norm(u0 - self.origin) > self.limit:
      raise AdvanceFailed('diverged')
    return super().advance(u0, nsteps)


def test_a_failed_trial_is_a_rejected_step_not_a_crash() -> None:
  model = _FailsFarFromStart(coupling=0.8, forcing=0.5)
  kept = model.free
  factor = _norm_factor(kept)
  equilibrium = np.linspace(-0.3, 0.4, N)
  objective = EnergyGrowth(model, equilibrium, 12, kept, factor.T @ factor,
                           scipy.linalg.solve_triangular(factor, np.eye(kept.size)), 0.8,
                           log=lambda _: None)
  start = np.random.default_rng(2).standard_normal(objective.dimension)
  start_state = equilibrium + objective.perturbation(start * 0.8 / np.linalg.norm(start))
  # Large rotations move the initial state far and fail; small ones succeed.
  model.origin, model.limit = start_state, 0.3
  messages: list[str] = []
  result = maximise(objective, start, max_iterations=3, tolerance=1e-12,
                    initial_angle=1.0, log=messages.append)
  assert any('advance failed' in m for m in messages)
  assert result.best.gain > result.start.gain


def test_state_floor_rejects_runs_that_dip_below_it() -> None:
  eq = np.array([1.0, 2.0, 5.0, 6.0])
  check = state_floor(eq, {'n': slice(0, 2), 'T': slice(2, 4)}, 0.5)
  fine = np.array([eq, eq * 0.9])
  assert check(fine) is None
  low = np.array([eq, [1.0, 0.4, 5.0, 6.0]])
  reason = check(low)
  assert reason is not None and 'min n' in reason and 'step 1' in reason
  with pytest.raises(ValueError, match='not positive'):
    state_floor(np.array([0.0, 1.0]), {'n': slice(0, 2)}, 0.5)


def test_an_inadmissible_run_is_a_rejected_trial() -> None:
  model, kept, factor, objective = _setup(coupling=0.8, forcing=0.5, amplitude=0.8)
  start = np.random.default_rng(6).standard_normal(objective.dimension)
  first = objective.evaluate(start * objective.amplitude / np.linalg.norm(start))
  # Admit only runs starting near the first one: a 1 rad rotation moves the initial
  # state ~0.8 and is rejected; the backed-off rotations are admitted.
  origin = first.trajectory[0]
  objective.admissible = (
    lambda traj: None if np.linalg.norm(traj[0] - origin) <= 0.3 else 'moved too far')
  messages: list[str] = []
  result = maximise(objective, start, max_iterations=4, tolerance=1e-12,
                    initial_angle=1.0, log=messages.append)
  assert any('inadmissible run' in m for m in messages)
  assert np.linalg.norm(result.best.trajectory[0] - origin) <= 0.3
  assert result.best.gain > first.gain
