"""Nonlinear optimal initial conditions: maximise energy growth by direct-adjoint looping.

The linear analysis finds the initial condition of unit norm that grows most
under `du/dt = L u`. Finite amplitude changes the answer. Here the full nonlinear
time advance -- the same backward-Euler steps the simulation code takes --
defines the gain

    G(a) = ||u(T; u_eq + d(a)) - u(T; u_eq)||_N^2 / A^2,    ||d(a)||_N = A,

the energy of the perturbation at `T`, measured against a baseline run from the
unperturbed state (a resistive equilibrium drifts on its own), in the scaled L2
norm `N`, per unit initial energy. The perturbation is `d(a) = X a` for a basis
`X` with `X^T N X = I`, so the constraint is the sphere `||a|| = A`.

Gradients are exact discrete adjoints. Each step solves
`F_dt(u_n) = F_0(u_{n-1})`; differentiating, `J_n du_n = M du_{n-1}` with
`J_n = dF_dt/du` at `u_n` and the (constant) mass Jacobian `M = dF_0/du`. So

    lambda_N = dE/du_N,   J_n^T mu = lambda_n,   lambda_{n-1} = M^T mu,

and `dE/du_0 = lambda_0`, one sparse factorisation per step. The ascent is
Riemannian conjugate gradient on the sphere with the rotation update
`a <- cos(t) a + sin(t) A d/|d|` (Foures, Caulfield & Schmid 2013), accepting a
step only when G grows; it stops when the tangential gradient is small
(`|g_t|/|g|`, the sine of the angle between `a` and the gradient).

The start is the linear optimal for the same timestep and step count, computed
from the Schur factor of the resolved subspace: as the amplitude goes to zero the
nonlinear problem reduces to that one, which makes it both the natural start and
a check of the whole chain.

* `Dynamics` -- what a time-advance model must provide; `AdvanceFailed` when it cannot.
* `discrete_adjoint` -- `dE/du_0` from a stored trajectory.
* `EnergyGrowth` -- the objective and its gradient on the control sphere.
* `state_floor` -- an admissibility check keeping positive fields away from zero.
* `subspace_basis` -- a real `N`-orthonormal basis of a (resolved) Schur subspace.
* `linear_optimal` -- the backward-Euler linear optimal in that basis.
* `maximise` -- the optimisation loop.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import scipy.linalg
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import splu

#: Rank cut for the real span of complex Schur vectors, relative to the largest.
SPAN_RANK_RTOL = 1e-8
#: Largest rotation angle per step: a quarter turn swaps a for the gradient direction.
MAX_ANGLE = 0.5 * np.pi
#: Rotations tried along one direction before falling back or giving up.
MAX_BACKTRACKS = 8


class AdvanceFailed(RuntimeError):
  """A model could not take a step (e.g. a Newton solve diverged).

  A trial rotation that fails is treated as rejected, so a large-amplitude search
  backs off instead of aborting; a failure at the starting point still propagates.
  """


class Dynamics(Protocol):
  """A time-advance model in global numbering.

  One step solves `F_dt(u_n) = F_0(u_{n-1})`; `step_jacobian` is `dF_dt/du` and
  `mass_jacobian` is `dF_0/du`, which must not depend on the state. `advance`
  raises `AdvanceFailed` when a step cannot be taken.
  """

  size: int

  def advance(self, u0: NDArray[np.float64], nsteps: int) -> NDArray[np.float64]:
    """All `nsteps + 1` states, `(nsteps + 1, size)`, starting with `u0`."""
    ...

  def step_jacobian(self, u: NDArray[np.float64]) -> Any:
    """Sparse `dF_dt/du` at `u`."""
    ...

  def mass_jacobian(self) -> Any:
    """Sparse `dF_0/du`."""
    ...


def discrete_adjoint(
  dynamics: Dynamics,
  trajectory: NDArray[np.float64],
  terminal: NDArray[np.float64],
  progress: Callable[[int, int], None] | None = None,
) -> NDArray[np.float64]:
  """`dE/du_0` for `E` with `dE/du_N = terminal`, back along a stored trajectory."""
  nsteps = trajectory.shape[0] - 1
  mass_t = sparse.csr_array(dynamics.mass_jacobian()).T.tocsr()
  lam = np.asarray(terminal, dtype=np.float64).copy()
  for n in range(nsteps, 0, -1):
    jac = sparse.csc_array(sparse.csr_array(dynamics.step_jacobian(trajectory[n])).T)
    mu = splu(jac).solve(lam)
    lam = mass_t @ mu
    if progress is not None:
      progress(nsteps - n + 1, nsteps)
  return np.asarray(lam, dtype=np.float64)


@dataclass
class Evaluation:
  """One forward run: the gain, its trajectory, and the perturbation energy in time."""

  control: NDArray[np.float64] = field(repr=False)
  gain: float
  #: `||u(t_n) - u_base(t_n)||_N^2 / A^2` at every step, the gain curve of this run.
  gain_curve: NDArray[np.float64] = field(repr=False)
  trajectory: NDArray[np.float64] = field(repr=False)


class EnergyGrowth:
  """`G(a)`: perturbation energy at the final step per unit initial energy.

  `kept` lists the global indices the norm acts on (the reduced fields, without
  boundary rows); `norm_matrix` is `N` on those, and `basis` is `X`, also on
  those, with `X^T N X = I`. The baseline run from `equilibrium` is made once.
  `admissible`, if given, inspects every trajectory and returns a reason to reject
  it (or None); a rejected run raises `AdvanceFailed`, so the search treats it like
  a run the model could not take.
  """

  def __init__(
    self,
    dynamics: Dynamics,
    equilibrium: NDArray[np.float64],
    nsteps: int,
    kept: NDArray[np.int64],
    norm_matrix: Any,
    basis: NDArray[np.float64],
    amplitude: float,
    log: Callable[[str], None] = print,
    admissible: Callable[[NDArray[np.float64]], str | None] | None = None,
  ) -> None:
    if nsteps < 1:
      raise ValueError('nsteps must be >= 1')
    if amplitude <= 0.0:
      raise ValueError('amplitude must be positive')
    if basis.shape[0] != kept.size:
      raise ValueError(f'basis has {basis.shape[0]} rows for {kept.size} kept entries')
    self.dynamics = dynamics
    self.equilibrium = np.asarray(equilibrium, dtype=np.float64)
    self.nsteps = int(nsteps)
    self.kept = np.asarray(kept, dtype=np.int64)
    self.norm = sparse.csr_array(norm_matrix)
    self.basis = np.asarray(basis, dtype=np.float64)
    self.amplitude = float(amplitude)
    self.log = log
    self.admissible = admissible
    self.forward_runs = 0
    self.adjoint_runs = 0
    baseline = dynamics.advance(self.equilibrium, self.nsteps)
    #: Baseline restricted to the kept entries, every step.
    self.baseline = np.ascontiguousarray(baseline[:, self.kept])

  @property
  def dimension(self) -> int:
    """Number of control coefficients."""
    return int(self.basis.shape[1])

  def perturbation(self, control: NDArray[np.float64]) -> NDArray[np.float64]:
    """The global initial perturbation `d(a)`."""
    out = np.zeros(self.dynamics.size, dtype=np.float64)
    out[self.kept] = self.basis @ control
    return out

  def energy(self, kept_values: NDArray[np.float64]) -> NDArray[np.float64]:
    """`x^T N x` for each row of `kept_values`."""
    rows = np.atleast_2d(kept_values)
    return np.einsum('ij,ij->i', rows @ self.norm.T, rows)

  def evaluate(self, control: NDArray[np.float64]) -> Evaluation:
    """One forward run from `u_eq + d(a)`."""
    trajectory = self.dynamics.advance(self.equilibrium + self.perturbation(control), self.nsteps)
    self.forward_runs += 1
    if self.admissible is not None:
      reason = self.admissible(trajectory)
      if reason is not None:
        raise AdvanceFailed(f'inadmissible run: {reason}')
    difference = trajectory[:, self.kept] - self.baseline
    curve = self.energy(difference) / self.amplitude**2
    return Evaluation(control=np.asarray(control, dtype=np.float64).copy(),
                      gain=float(curve[-1]), gain_curve=curve, trajectory=trajectory)

  def gradient(self, evaluation: Evaluation) -> NDArray[np.float64]:
    """`dG/da` at an evaluated point, by the discrete adjoint."""
    difference = evaluation.trajectory[-1, self.kept] - self.baseline[-1]
    terminal = np.zeros(self.dynamics.size, dtype=np.float64)
    terminal[self.kept] = 2.0 * (self.norm @ difference)

    def progress(done: int, total: int) -> None:
      if done == total or done % max(1, total // 4) == 0:
        self.log(f'  adjoint: {done}/{total} steps')

    lam0 = discrete_adjoint(self.dynamics, evaluation.trajectory, terminal, progress)
    self.adjoint_runs += 1
    return np.asarray(self.basis.T @ lam0[self.kept], dtype=np.float64) / self.amplitude**2


def subspace_basis(
  schur_z: NDArray[np.complexfloating],
  to_basis: Callable[[NDArray[np.float64]], NDArray[np.float64]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
  """A real orthonormal basis `Q` of span(`schur_z`) in norm coordinates, and `X = R^-1 Q`.

  For a real operator and a conjugate-closed kept set the real span has the same
  dimension as the complex one, and is invariant under the generator.
  """
  stacked = np.hstack([schur_z.real, schur_z.imag])
  left, values, _ = np.linalg.svd(stacked, full_matrices=False)
  rank = int(np.count_nonzero(values > SPAN_RANK_RTOL * values[0]))
  if rank != schur_z.shape[1]:
    raise ValueError(
      f'the real span of {schur_z.shape[1]} Schur vectors has dimension {rank}: the kept '
      f'set is not conjugate-closed, so it has no real invariant basis')
  q = np.ascontiguousarray(left[:, :rank])
  return q, np.asarray(to_basis(q), dtype=np.float64)


def state_floor(
  equilibrium: NDArray[np.float64],
  blocks: dict[str, slice],
  fraction: float,
) -> Callable[[NDArray[np.float64]], str | None]:
  """Reject runs where a field drops below `fraction` of its equilibrium minimum.

  For positive fields (density, temperature): a large perturbation can drive them
  towards zero, where the model's 1/n terms make growth unphysical or the solve
  fail. The check covers every state of the run, not only the initial one.
  """
  if not 0.0 < fraction < 1.0:
    raise ValueError(f'floor fraction must be in (0, 1), got {fraction}')
  floors = {name: fraction * float(equilibrium[sl].min()) for name, sl in blocks.items()}
  for name, floor in floors.items():
    if floor <= 0.0:
      raise ValueError(f'{name} is not positive at equilibrium, so it cannot have a floor')

  def check(trajectory: NDArray[np.float64]) -> str | None:
    for name, sl in blocks.items():
      low = float(trajectory[:, sl].min())
      if low < floors[name]:
        step = int(np.unravel_index(np.argmin(trajectory[:, sl]), trajectory[:, sl].shape)[0])
        return f'min {name} {low:.4g} < floor {floors[name]:.4g} at step {step}'
    return None

  return check


@dataclass(frozen=True)
class LinearOptimal:
  """The backward-Euler linear optimal for `nsteps` steps of `dt`, in basis coordinates."""

  #: Unit control vector maximising `||Phi a||`.
  control: NDArray[np.float64] = field(repr=False)
  #: `sigma_1^2` of the step propagator: the linear gain.
  gain: float
  #: `sigma_2^2`; equal to `gain` when the optimum has a symmetric twin.
  second_gain: float
  #: Linear gain curve of `control` at every step.
  gain_curve: NDArray[np.float64] = field(repr=False)
  #: The propagator in basis coordinates, `(m, m)`.
  propagator: NDArray[np.float64] = field(repr=False)


def linear_optimal(
  schur_t: NDArray[np.complexfloating],
  schur_z: NDArray[np.complexfloating],
  q: NDArray[np.float64],
  dt: float,
  nsteps: int,
) -> LinearOptimal:
  """The linear optimal of `nsteps` backward-Euler steps, on the subspace `Z` spans.

  `B Z = Z T` with `B` the generator in norm coordinates, so a step on the
  subspace is `(I - dt T)^-1` in Schur coordinates, and `Phi = Q^T Z S^n Z* Q` in
  the real basis `Q` of the same span.
  """
  m = schur_t.shape[0]
  step = scipy.linalg.solve_triangular(
    np.eye(m) - dt * schur_t, np.eye(m, dtype=np.complex128), lower=False)
  coords = schur_z.conj().T @ q
  propagated = coords
  for _ in range(nsteps):
    propagated = step @ propagated
  phi_complex = q.T @ (schur_z @ propagated)
  if np.abs(phi_complex.imag).max() > 1e-8 * max(np.abs(phi_complex).max(), 1e-300):
    raise ValueError('the step propagator is not real on this basis')
  phi = np.ascontiguousarray(phi_complex.real)
  _, sigma, vt = np.linalg.svd(phi)
  control = np.asarray(vt[0], dtype=np.float64)
  # Sign convention: largest entry positive, so reruns agree.
  control *= np.sign(control[np.argmax(np.abs(control))])
  # Schur vectors are orthonormal, so ||y_n|| is the norm of the Schur coordinates.
  state = coords @ control
  curve = np.empty(nsteps + 1)
  for n in range(nsteps + 1):
    curve[n] = float(np.linalg.norm(state)) ** 2
    state = step @ state
  return LinearOptimal(control=control, gain=float(sigma[0] ** 2),
                       second_gain=float(sigma[1] ** 2) if sigma.size > 1 else 0.0,
                       gain_curve=curve, propagator=phi)


@dataclass
class Iteration:
  """One accepted (or final, rejected) step of the ascent."""

  index: int
  gain: float
  #: `|g_t| / |g|`: zero at a stationary point on the sphere.
  residual: float
  angle: float
  direction: str
  forward_runs: int
  adjoint_runs: int

  def describe(self) -> dict[str, Any]:
    """JSON-ready dictionary."""
    return {
      'iteration': self.index, 'gain': self.gain, 'residual': self.residual,
      'angle': self.angle, 'direction': self.direction,
      'forward_runs': self.forward_runs, 'adjoint_runs': self.adjoint_runs,
    }


@dataclass
class OptimisationResult:
  """Where the ascent ended, and how it got there."""

  best: Evaluation
  start: Evaluation
  history: list[Iteration]
  converged: bool
  reason: str


def _tangent(vector: NDArray[np.float64], point: NDArray[np.float64]) -> NDArray[np.float64]:
  """Project onto the tangent space of the sphere at `point`."""
  return np.asarray(vector - (vector @ point) / (point @ point) * point, dtype=np.float64)


def maximise(
  objective: EnergyGrowth,
  start: NDArray[np.float64],
  max_iterations: int,
  tolerance: float,
  initial_angle: float,
  conjugate: bool = True,
  log: Callable[[str], None] = print,
) -> OptimisationResult:
  """Maximise `G` on the sphere `||a|| = A` from `start` (rescaled onto it)."""
  if not 0.0 < initial_angle <= MAX_ANGLE:
    raise ValueError(f'initial angle must be in (0, pi/2], got {initial_angle}')
  amplitude = objective.amplitude
  a = np.asarray(start, dtype=np.float64) * (amplitude / np.linalg.norm(start))
  current = objective.evaluate(a)
  first = current
  log(f'start: G = {current.gain:.6g}')
  history: list[Iteration] = []
  angle = initial_angle
  previous_grad: NDArray[np.float64] | None = None
  previous_dir: NDArray[np.float64] | None = None
  converged, reason = False, f'reached {max_iterations} iterations'

  for it in range(max_iterations):
    grad = objective.gradient(current)
    tangent = _tangent(grad, current.control)
    gnorm = float(np.linalg.norm(grad))
    residual = float(np.linalg.norm(tangent) / gnorm) if gnorm > 0.0 else 0.0
    log(f'iteration {it}: G = {current.gain:.6g}, residual |g_t|/|g| = {residual:.3e}')
    if residual < tolerance:
      history.append(Iteration(it, current.gain, residual, 0.0, 'none',
                               objective.forward_runs, objective.adjoint_runs))
      converged, reason = True, f'residual {residual:.3e} < tolerance {tolerance:g}'
      break

    # Polak-Ribiere+ on the sphere: the old quantities are carried over by projection.
    direction, kind = tangent, 'steepest'
    if conjugate and previous_grad is not None and previous_dir is not None:
      old_grad = _tangent(previous_grad, current.control)
      beta = max(0.0, float(tangent @ (tangent - old_grad)) / float(previous_grad @ previous_grad))
      candidate = tangent + beta * _tangent(previous_dir, current.control)
      if beta > 0.0 and float(candidate @ tangent) > 0.0:
        direction, kind = candidate, 'conjugate'

    accepted: Evaluation | None = None
    estimate = 2.0 * angle
    for attempt in range(2):
      unit = direction / np.linalg.norm(direction)
      # dG/dt at t = 0 along the geodesic, exact from the adjoint.
      slope = amplitude * float(grad @ unit)
      for _ in range(MAX_BACKTRACKS):
        rotated = np.cos(angle) * current.control + np.sin(angle) * amplitude * unit
        try:
          trial = objective.evaluate(rotated)
        except AdvanceFailed as err:
          log(f'  {kind} rotation {angle:.3e} rad: advance failed ({err}); backing off')
          angle *= 0.25
          continue
        log(f'  {kind} rotation {angle:.3e} rad: G = {trial.gain:.6g}')
        # Parabola through G(0), its slope and G(angle): where it peaks.
        curvature = (trial.gain - current.gain - slope * angle) / angle**2
        estimate = -slope / (2.0 * curvature) if curvature < 0.0 else 2.0 * angle
        if trial.gain > current.gain:
          accepted = trial
          break
        angle = min(0.5 * angle, max(0.1 * angle, estimate))
      if accepted is not None or kind == 'steepest' or attempt == 1:
        break
      # A conjugate direction that never ascends is dropped for the gradient itself.
      direction, kind, angle = tangent, 'steepest', initial_angle

    if accepted is None:
      history.append(Iteration(it, current.gain, residual, angle, kind,
                               objective.forward_runs, objective.adjoint_runs))
      reason = 'no rotation along the gradient increased G (resolution of the line search)'
      break
    history.append(Iteration(it, accepted.gain, residual, angle, kind,
                             objective.forward_runs, objective.adjoint_runs))
    # Transport the direction to the new point: the geodesic's velocity there.
    previous_dir = direction
    previous_grad = grad
    current = accepted
    # Next step: the parabola's peak, kept within a factor 2 of the step that worked.
    angle = min(MAX_ANGLE, min(2.0 * angle, max(0.5 * angle, estimate)))

  return OptimisationResult(best=current, start=first, history=history,
                            converged=converged, reason=reason)
