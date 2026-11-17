"""Fully resolved run configuration.

No `None` and no `argparse.Namespace`: the CLI resolves everything once and the
pipeline reads plain fields. Validation happens at construction, so an invalid
run fails before any matrix is loaded.

* `RunConfig` -- everything `nonmodal run` needs.
* `PseudomodeConfig` -- everything `nonmodal pseudomode` needs.
* `KreissConfig` -- everything `nonmodal kreiss` needs.
* `FluxConfig` -- everything `nonmodal flux` needs.
* `OptimalConfig` -- everything `nonmodal optimal` needs.
* `PlotConfig` -- everything `nonmodal plot` needs.
"""

import math
from dataclasses import dataclass, field

from .kreiss import DEFAULT_AXIS_POINTS, DEFAULT_OFFAXIS_X, DEFAULT_OFFAXIS_Y
from .operator import DEFAULT_TIMESTEP
from .pseudospectrum import DEFAULT_MODE_TOL
from .resolution import DEFAULT_RESOLUTION_CUTOFF
from .sampling import PointSource

DEFAULT_N_EIGVECS = 40
DEFAULT_REFINE_ROUNDS = 4
DEFAULT_NLEVELS = 16
DEFAULT_MIN_LEVEL = 1e-7
DEFAULT_PLOT_MESH = 400
DEFAULT_MODE_DIR = 'pseudomodes'
DEFAULT_CURVE_TAU_MIN = 0.01
DEFAULT_CURVE_TAU_MAX = 1000.0
DEFAULT_CURVE_POINTS = 241
#: Where OFT's plotting pass puts the 2D plot file, relative to the run directory.
DEFAULT_MESH_FILE = './all/oft_xdmf.0001.h5'


@dataclass(frozen=True)
class RunConfig:
  """Everything `nonmodal run` needs."""

  source: PointSource
  jacobian: str = './lin_ops.h5'
  massmat: str = './mass_mat.h5'
  cache_dir: str = '.'
  output_dir: str = 'pseudospectrum'
  nprocs: int = 128
  #: Ceiling on extra evaluations refinement may spend; 0 disables it.
  refine_points: int = 0
  #: Rounds to spread `refine_points` over, one worker-pool trip each.
  refine_rounds: int = DEFAULT_REFINE_ROUNDS
  #: Force full-plane sampling; otherwise decided from the operator itself.
  force_full_plane: bool = False
  #: Timestep of the implicit solve; it defines the effective operator.
  timestep: float = DEFAULT_TIMESTEP
  #: How many eigenvectors to compute and write out as restart files.
  n_eigvecs: int = DEFAULT_N_EIGVECS
  #: Laplacian stiffness of the export, which decides which modes are resolved.
  stiffmat: str = './stiff_mat.h5'
  #: Keep modes whose worst field has k_f / k_max below this.
  resolution_cutoff: float = DEFAULT_RESOLUTION_CUTOFF
  #: Analyse all of L, unresolved grid modes included.
  all_modes: bool = False
  run_tag: str = ''
  case_tag: str = ''

  def __post_init__(self) -> None:
    if self.nprocs < 1:
      raise ValueError('nprocs must be >= 1')
    if self.refine_points < 0:
      raise ValueError('refine-points must be >= 0')
    if self.refine_rounds < 1:
      raise ValueError('refine-rounds must be >= 1')
    if self.timestep <= 0.0:
      raise ValueError('timestep must be positive')
    if not 0.0 < self.resolution_cutoff <= 1.0:
      raise ValueError('resolution-cutoff must be in (0, 1]')
    if self.n_eigvecs < 1:
      raise ValueError('n-eigvecs must be >= 1')


@dataclass(frozen=True)
class PseudomodeConfig:
  """Everything `nonmodal pseudomode` needs.

  A compute command, but each point `z` is given rather than searched for.
  """

  #: The points to extract modes at, given explicitly.
  points: tuple[complex, ...] = ()
  jacobian: str = './lin_ops.h5'
  massmat: str = './mass_mat.h5'
  cache_dir: str = '.'
  output_dir: str = 'pseudospectrum'
  #: Subdirectory for the restarts, kept apart from `eigvecs_plot/`.
  mode_dir: str = DEFAULT_MODE_DIR
  #: Restart files per mode; 1 is the amplitude-maximising phase.
  phases: int = 1
  tol: float = DEFAULT_MODE_TOL
  timestep: float = DEFAULT_TIMESTEP
  #: Laplacian stiffness of the export, which decides which modes are resolved.
  stiffmat: str = './stiff_mat.h5'
  #: Keep modes whose worst field has k_f / k_max below this.
  resolution_cutoff: float = DEFAULT_RESOLUTION_CUTOFF
  #: Analyse all of L, unresolved grid modes included.
  all_modes: bool = False
  run_tag: str = ''
  case_tag: str = ''

  def __post_init__(self) -> None:
    if not self.points:
      raise ValueError('at least one --at point is required')
    if self.phases < 1:
      raise ValueError('phases must be >= 1')
    if self.tol <= 0.0:
      raise ValueError('mode-tol must be positive')
    if self.timestep <= 0.0:
      raise ValueError('timestep must be positive')
    if not 0.0 < self.resolution_cutoff <= 1.0:
      raise ValueError('resolution-cutoff must be in (0, 1]')


@dataclass(frozen=True)
class KreissConfig:
  """Everything `nonmodal kreiss` needs.

  A compute command: the operator and its Schur factor, then a real-axis
  search with an off-axis check. No sampled run is needed to seed it.
  """

  jacobian: str = './lin_ops.h5'
  massmat: str = './mass_mat.h5'
  cache_dir: str = '.'
  output_dir: str = 'pseudospectrum'
  #: Log-spaced points along the positive real axis before refinement.
  axis_points: int = DEFAULT_AXIS_POINTS
  #: The off-axis check's grid: log-spaced columns in Re z and rows in Im z.
  offaxis_x: int = DEFAULT_OFFAXIS_X
  offaxis_y: int = DEFAULT_OFFAXIS_Y
  nprocs: int = 128
  tol: float = DEFAULT_MODE_TOL
  timestep: float = DEFAULT_TIMESTEP
  #: Laplacian stiffness of the export, which decides which modes are resolved.
  stiffmat: str = './stiff_mat.h5'
  #: Keep modes whose worst field has k_f / k_max below this.
  resolution_cutoff: float = DEFAULT_RESOLUTION_CUTOFF
  #: Analyse all of L, unresolved grid modes included.
  all_modes: bool = False
  run_tag: str = ''
  case_tag: str = ''

  def __post_init__(self) -> None:
    if self.axis_points < 3:
      raise ValueError('axis-points must be >= 3')
    if self.offaxis_x < 2 or self.offaxis_y < 2:
      raise ValueError('offaxis-x and offaxis-y must be >= 2')
    if self.nprocs < 1:
      raise ValueError('nprocs must be >= 1')
    if self.tol <= 0.0:
      raise ValueError('kreiss-tol must be positive')
    if self.timestep <= 0.0:
      raise ValueError('timestep must be positive')
    if not 0.0 < self.resolution_cutoff <= 1.0:
      raise ValueError('resolution-cutoff must be in (0, 1]')


@dataclass(frozen=True)
class FluxConfig:
  """Everything `nonmodal flux` needs.

  Times are in Alfven times, read from the deck, since that is how targets are
  chosen; outputs record seconds as well.
  """

  #: Times to build optimal seeds for [tau_A]; may be empty for the curve alone.
  targets_tau: tuple[float, ...] = ()
  #: Log-spaced G(t) curve from `curve_tau_min` to `curve_tau_max` [tau_A].
  curve_tau_min: float = DEFAULT_CURVE_TAU_MIN
  curve_tau_max: float = DEFAULT_CURVE_TAU_MAX
  curve_points: int = DEFAULT_CURVE_POINTS
  #: Fourier harmonic m of the observable, k = 2 pi m / L_x.
  harmonic: int = 1
  #: The line the flux is measured on [m]; must be a line of element edges.
  sheet_z: float = 0.0
  #: OFT 2D plot file whose plotting mesh gives the DOF positions.
  mesh_file: str = DEFAULT_MESH_FILE
  jacobian: str = './lin_ops.h5'
  massmat: str = './mass_mat.h5'
  cache_dir: str = '.'
  output_dir: str = 'flux'
  timestep: float = DEFAULT_TIMESTEP
  #: Laplacian stiffness of the export, which decides which modes are resolved.
  stiffmat: str = './stiff_mat.h5'
  #: Keep modes whose worst field has k_f / k_max below this.
  resolution_cutoff: float = DEFAULT_RESOLUTION_CUTOFF
  #: Analyse all of L, unresolved grid modes included.
  all_modes: bool = False
  run_tag: str = ''
  case_tag: str = ''

  def __post_init__(self) -> None:
    if any(t <= 0.0 for t in self.targets_tau):
      raise ValueError('target-tau must be positive')
    if self.curve_tau_min <= 0.0 or self.curve_tau_max <= self.curve_tau_min:
      raise ValueError('need 0 < curve-tau-min < curve-tau-max')
    if self.curve_points < 2:
      raise ValueError('curve-points must be >= 2')
    if self.harmonic < 1:
      raise ValueError('harmonic must be >= 1')
    if self.timestep <= 0.0:
      raise ValueError('timestep must be positive')
    if not 0.0 < self.resolution_cutoff <= 1.0:
      raise ValueError('resolution-cutoff must be in (0, 1]')


#: Defaults of `nonmodal optimal`.
DEFAULT_OPT_MAX_ITERATIONS = 20
DEFAULT_OPT_TOLERANCE = 1e-3
DEFAULT_OPT_INITIAL_ANGLE = 0.05
DEFAULT_NEWTON_TOL = 1e-9
DEFAULT_MODEL_THREADS = 8
DEFAULT_EQUILIBRIUM = './xmhd2d_eq.rst'
OPTIMAL_STARTS = ('linear', 'random')


@dataclass(frozen=True)
class OptimalConfig:
  """Everything `nonmodal optimal` needs.

  The nonlinear model is advanced in-process by the OFT fork's Python interface,
  built from the deck beside the Jacobian, from the equilibrium restart. The
  target time is in Alfven times; the step count is the nearest integer number of
  `advance_dt` steps, and the time actually reached is recorded.
  """

  #: Time at which the perturbation energy is maximised [tau_A].
  target_tau: float = 0.0
  #: Initial perturbation size, in the scaled L2 norm (1 ~ 22% RMS on the 20x6z box).
  amplitude: float = 0.0
  #: Timestep of the nonlinear advance [s]; need not equal the export's.
  advance_dt: float = 0.0
  max_iterations: int = DEFAULT_OPT_MAX_ITERATIONS
  #: Stop when |g_t|/|g|, the sine of the angle between control and gradient, is below this.
  tolerance: float = DEFAULT_OPT_TOLERANCE
  #: First rotation angle on the sphere [rad]; adapted after every step.
  initial_angle: float = DEFAULT_OPT_INITIAL_ANGLE
  #: 'linear' starts from the linear optimal of the same steps, 'random' from a random control.
  start: str = 'linear'
  random_seed: int = 0
  #: Polak-Ribiere conjugate directions; False is plain steepest ascent.
  conjugate: bool = True
  #: Reject runs where n or T falls below this fraction of its equilibrium minimum; 0 = off.
  state_floor: float = 0.0
  #: Absolute Newton tolerance of every step.
  newton_tol: float = DEFAULT_NEWTON_TOL
  #: OpenMP threads of the model (it runs in this process).
  model_threads: int = DEFAULT_MODEL_THREADS
  #: Restart file holding the full unperturbed state.
  equilibrium: str = DEFAULT_EQUILIBRIUM
  #: XML preconditioner definition; '' looks for oft_in.xml beside the deck.
  xml_file: str = ''
  jacobian: str = './lin_ops.h5'
  massmat: str = './mass_mat.h5'
  cache_dir: str = '.'
  output_dir: str = 'optimal'
  timestep: float = DEFAULT_TIMESTEP
  stiffmat: str = './stiff_mat.h5'
  resolution_cutoff: float = DEFAULT_RESOLUTION_CUTOFF
  all_modes: bool = False
  run_tag: str = ''
  case_tag: str = ''

  def __post_init__(self) -> None:
    if self.target_tau <= 0.0:
      raise ValueError('target-tau must be positive')
    if self.amplitude <= 0.0:
      raise ValueError('amplitude must be positive')
    if self.advance_dt <= 0.0:
      raise ValueError('advance-dt must be positive')
    if self.max_iterations < 0:
      raise ValueError('max-iterations must be >= 0')
    if self.tolerance <= 0.0:
      raise ValueError('tolerance must be positive')
    if not 0.0 < self.initial_angle <= 0.5 * math.pi:
      raise ValueError('initial-angle must be in (0, pi/2]')
    if self.start not in OPTIMAL_STARTS:
      raise ValueError(f'start must be one of {OPTIMAL_STARTS}')
    if not 0.0 <= self.state_floor < 1.0:
      raise ValueError('state-floor must be in [0, 1)')
    if self.newton_tol <= 0.0:
      raise ValueError('newton-tol must be positive')
    if self.model_threads < 1:
      raise ValueError('model-threads must be >= 1')
    if self.timestep <= 0.0:
      raise ValueError('timestep must be positive')
    if not 0.0 < self.resolution_cutoff <= 1.0:
      raise ValueError('resolution-cutoff must be in (0, 1]')


@dataclass(frozen=True)
class PlotConfig:
  """Everything `nonmodal plot` needs.

  Reads a finished run directory: no HDF5, no operator, no caches.
  """

  output_dir: str = 'pseudospectrum'
  plot_name: str = 'pseudoplot_default.html'
  nlevels: int = DEFAULT_NLEVELS
  min_level: float = DEFAULT_MIN_LEVEL
  #: Side length of the heatmap's mesh; contours do not use it.
  mesh: int = DEFAULT_PLOT_MESH
  #: Embed plotly.js instead of linking the CDN, so plots render offline.
  inline_js: bool = False
  levels: tuple[float, ...] = field(default_factory=tuple)

  def __post_init__(self) -> None:
    if self.nlevels < 1:
      raise ValueError('nlevels must be >= 1')
    if self.min_level <= 0.0:
      raise ValueError('min-level must be positive')
    if self.mesh < 2:
      raise ValueError('plot-mesh must be >= 2')
