"""The 2D MUG xMHD model, run in-process, as a `Dynamics` for the optimiser.

Wraps `OpenFUSIONToolkit.MUG.XMHD2D` (the Python interface on the `nonmodal-optimal`
branch of the OFT fork). It is imported only when a model is built, so the rest
of the package -- and its tests -- never need OFT.

Every vector here is in global numbering, the numbering `lin_ops.h5` writes as
`lg`, so the reduction mask, norm matrix and Schur caches of an export apply to
it directly. `XMHD2DDynamics` checks that the model's numbering matches the
export's before anything uses it.
"""

import os
import time
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .matrices import HDF5Matrix
from .optimal import AdvanceFailed

#: Default XML preconditioner definition, looked for beside the deck.
DEFAULT_XML_NAME = 'oft_in.xml'


class ModelError(AdvanceFailed):
  """The model could not advance (a Newton solve failed)."""


class XMHD2DDynamics:
  """Backward-Euler advance of the 2D xMHD model at a fixed timestep."""

  def __init__(
    self,
    deck: str,
    dt: float,
    threads: int,
    newton_tol: float,
    xml_file: str | None = None,
    layout_jacobian: str | None = None,
  ) -> None:
    from OpenFUSIONToolkit import OFT_env  # noqa: PLC0415 -- optional dependency
    from OpenFUSIONToolkit.MUG import XMHD2D  # noqa: PLC0415

    if dt <= 0.0:
      raise ValueError('dt must be positive')
    if xml_file is None:
      beside = os.path.join(os.path.dirname(os.path.abspath(deck)), DEFAULT_XML_NAME)
      xml_file = beside if os.path.isfile(beside) else None
    self.env = OFT_env(nthreads=threads, quiet=True)
    self.model = XMHD2D.from_deck(self.env, deck, xml_file=xml_file, nl_tol=newton_tol)
    self.deck = os.path.abspath(deck)
    self.xml_file = None if xml_file is None else os.path.abspath(xml_file)
    self.dt = float(dt)
    self.size = int(self.model.nglobal)
    self.newton_tol = float(newton_tol)
    self._mass: Any = None
    self.advance_seconds = 0.0
    self.jacobian_seconds = 0.0
    if layout_jacobian is not None:
      layout = HDF5Matrix(layout_jacobian, '/jacobian')
      if layout.nrg != self.size or not np.array_equal(layout.lg, self.model.lg):
        raise ValueError(
          f'the model numbering ({self.size} global entries) does not match the export '
          f'{layout_jacobian} ({layout.nrg}); the deck and the export must describe the same mesh')

  def advance(self, u0: NDArray[np.float64], nsteps: int) -> NDArray[np.float64]:
    """All states of `nsteps` steps from `u0`; raises `ModelError` if a step fails."""
    if self._mass is None:
      self._assemble_mass(u0)
    start = time.perf_counter()
    out = self.model.advance(u0, self.dt, nsteps, store=True)
    self.advance_seconds += time.perf_counter() - start
    if out['failed_step']:
      raise ModelError(f'Newton solve failed at step {out["failed_step"]} of {nsteps}')
    return np.asarray(out['trajectory'], dtype=np.float64)

  def step_jacobian(self, u: NDArray[np.float64]) -> Any:
    """`dF_dt/du` at `u` (global, CSR)."""
    start = time.perf_counter()
    jac = self.model.jacobian(u, self.dt)
    self.jacobian_seconds += time.perf_counter() - start
    return jac

  def _assemble_mass(self, state: NDArray[np.float64]) -> None:
    # The mass term is linear, but the assembly shares code with terms divided by
    # the density, so it needs a physical state (at u = 0 they give 0/0).
    mass = self.model.jacobian(state, 0.0)
    if not np.isfinite(mass.data).all():
      raise ValueError('the mass Jacobian is not finite at the first state advanced from')
    self._mass = mass

  def mass_jacobian(self) -> Any:
    """`dF_0/du`, assembled at the first state advanced from; it is state-independent."""
    if self._mass is None:
      raise RuntimeError('advance once before asking for the mass Jacobian')
    return self._mass

  def load_restart(self, path: str) -> NDArray[np.float64]:
    """A global state from an `xmhd_2d` restart file."""
    return np.asarray(self.model.load_restart(path), dtype=np.float64)

  def save_restart(self, path: str, state: NDArray[np.float64]) -> None:
    """Write a global state as an `xmhd_2d` restart file."""
    self.model.save_restart(path, state, t=0.0, dt=self.dt)

  def describe(self) -> dict[str, Any]:
    """JSON-ready record of the model."""
    return {
      'model': 'OpenFUSIONToolkit.MUG.XMHD2D (2D MUG xMHD, backward Euler, fixed dt)',
      'deck': self.deck,
      'xml_file': self.xml_file,
      'dt_s': self.dt,
      'global_size': self.size,
      'newton_tol': self.newton_tol,
      'parameters': {k: v for k, v in self.model.params.items() if k not in ('lin_tol', 'nl_tol')},
    }
