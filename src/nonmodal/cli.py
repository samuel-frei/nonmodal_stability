"""Command-line interface.

Six subcommands, because their requirements differ: `run` and `kreiss` need
the HDF5 matrices and a machine with cores, `pseudomode` and `flux` need the
operator but not the cores, `optimal` also runs the nonlinear model in-process
(the OFT fork's Python package), `plot` needs only a finished output directory.
This is the only module that touches `argparse.Namespace`. A flag that cannot
take effect in the given mode raises rather than being ignored.

* `build_parser` / `parse_args` -- the argparse surface.
* `run_config_from_args` / `pseudomode_config_from_args` /
  `kreiss_config_from_args` / `flux_config_from_args` /
  `optimal_config_from_args` / `plot_config_from_args` -- resolve a `Namespace`
  into a frozen config.
* `main` -- console entry point; dispatches to `pipeline`.
"""

import argparse

from .config import (
  DEFAULT_CURVE_POINTS,
  DEFAULT_CURVE_TAU_MAX,
  DEFAULT_CURVE_TAU_MIN,
  DEFAULT_EQUILIBRIUM,
  DEFAULT_MESH_FILE,
  DEFAULT_MIN_LEVEL,
  DEFAULT_MODE_DIR,
  DEFAULT_MODEL_THREADS,
  DEFAULT_N_EIGVECS,
  DEFAULT_NEWTON_TOL,
  DEFAULT_NLEVELS,
  DEFAULT_OPT_INITIAL_ANGLE,
  DEFAULT_OPT_MAX_ITERATIONS,
  DEFAULT_OPT_TOLERANCE,
  DEFAULT_REFINE_ROUNDS,
  OPTIMAL_STARTS,
  FluxConfig,
  KreissConfig,
  OptimalConfig,
  PlotConfig,
  PseudomodeConfig,
  RunConfig,
)
from .kreiss import DEFAULT_AXIS_POINTS, DEFAULT_OFFAXIS_X, DEFAULT_OFFAXIS_Y
from .operator import DEFAULT_TIMESTEP
from .pipeline import (
  flux_run,
  kreiss_run,
  optimal_run,
  plot_run,
  pseudomode_run,
  run_pipeline,
)
from .pseudospectrum import DEFAULT_MODE_TOL
from .resolution import DEFAULT_RESOLUTION_CUTOFF
from .sampling import (
  DEFAULT_BOUNDS_PAD,
  DEFAULT_GRID_NX,
  DEFAULT_GRID_NY,
  FileSource,
  PointSource,
  SpectrumSource,
)


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
  grid = parser.add_argument_group('initial grid')
  grid.add_argument('--grid-nx', type=int, default=DEFAULT_GRID_NX,
                    help=f'Columns in the initial lattice (default '
                         f'{DEFAULT_GRID_NX}). Keep it coarse and spend the rest '
                         f'of the budget on --refine-points.')
  grid.add_argument('--grid-ny', type=int, default=DEFAULT_GRID_NY,
                    help=f'Rows in the initial lattice (default {DEFAULT_GRID_NY}).')
  grid.add_argument('--bounds-pad', type=float, default=DEFAULT_BOUNDS_PAD,
                    help='Padding around the spectrum, as a fraction of the '
                         'spectral span. The sampled region is always derived '
                         'from the spectrum.')
  grid.add_argument('--grid-npy', type=str, default='',
                    help='Optional .npy file of flat complex points to sample '
                         'instead of the spectrum-derived lattice.')

  refine = parser.add_argument_group('adaptive refinement')
  refine.add_argument('--refine-points', type=int, default=0,
                      help='Spend up to this many extra evaluations refining onto '
                           'features, on top of the initial grid (0 disables '
                           'refinement). A ceiling, not a guarantee: each round '
                           'inserts at most one point per triangle, so a large '
                           'request needs several --refine-rounds. This is the '
                           'intended way to reach resolution -- it measurably beats '
                           'sampling a finer uniform lattice on strongly non-normal '
                           'operators.')
  refine.add_argument('--refine-rounds', type=int, default=DEFAULT_REFINE_ROUNDS,
                      help=f'Rounds to spread --refine-points over (default '
                           f'{DEFAULT_REFINE_ROUNDS}). More rounds adapt more '
                           f'closely, at one worker-pool round trip each.')

  op = parser.add_argument_group('operator')
  op.add_argument('--jacobian', type=str, default='./lin_ops.h5',
                  help='HDF5 file holding the /jacobian matrix.')
  op.add_argument('--massmat', type=str, default='./mass_mat.h5',
                  help='HDF5 file holding the /massmat matrix.')
  op.add_argument('--timestep', type=float, default=None,
                  help='Timestep of the implicit solve that produced the '
                       'Jacobian. Only used to recover the generator L from '
                       'J = M + dt*K; it must equal dt in the input deck, and '
                       'any other value is rejected.')
  op.add_argument('--n-eigvecs', type=int, default=None,
                  help='How many eigenvectors to compute and write as restart '
                       'files.')
  op.add_argument('--no-half-plane', action='store_true',
                  help='Sample the full plane even for a real operator, instead '
                       'of halving the work via conjugate symmetry.')

  out = parser.add_argument_group('output')
  out.add_argument('--nprocs', type=int, default=128, help='Worker process count.')
  out.add_argument('--cache-dir', type=str, default='.',
                   help='Directory for the reduced-operator, eigenvalue and Schur '
                        'caches. Caches are reused by filename alone and are NOT '
                        'invalidated when inputs change; delete them '
                        'by hand.')
  out.add_argument('--output-dir', type=str, default='pseudospectrum',
                   help='Output directory for samples and metadata.')
  out.add_argument('--run-tag', type=str, default='',
                   help='Batch-level run identifier for metadata tracking.')
  out.add_argument('--case-tag', type=str, default='',
                   help='Case identifier for metadata tracking.')


def _add_subspace_arguments(parser: argparse.ArgumentParser) -> None:
  sub = parser.add_argument_group('subspace')
  sub.add_argument('--stiffmat', type=str, default=None,
                   help='HDF5 file holding the /stiffmat Laplacian, written beside the '
                        'mass matrix by linear runs of the nonmodal OFT fork (default '
                        './stiff_mat.h5).')
  sub.add_argument('--resolution-cutoff', type=float, default=None,
                   help=f'Analyse only modes that the mesh resolves: in every field a '
                        f'mode occupies, its effective wavenumber must be below this '
                        f'fraction of the largest the mesh can hold (default '
                        f'{DEFAULT_RESOLUTION_CUTOFF:g}). The Schur form is restricted '
                        f'to their invariant subspace.')
  sub.add_argument('--all-modes', action='store_true',
                   help='Analyse all of L, unresolved grid modes included. Needs no '
                        'stiffness matrix.')


def _subspace_args(args: argparse.Namespace) -> tuple[str, float, bool]:
  """Config fields for the restriction; its flags are rejected with --all-modes."""
  if args.all_modes:
    inert = [flag for flag, value in (('--stiffmat', args.stiffmat),
                                      ('--resolution-cutoff', args.resolution_cutoff))
             if value is not None]
    if inert:
      raise ValueError(
        f'--all-modes analyses the whole operator, so {", ".join(inert)} would '
        f'have no effect')
  stiffmat = './stiff_mat.h5' if args.stiffmat is None else str(args.stiffmat)
  cutoff = (DEFAULT_RESOLUTION_CUTOFF if args.resolution_cutoff is None
            else float(args.resolution_cutoff))
  return stiffmat, cutoff, bool(args.all_modes)


def _complex_arg(text: str) -> complex:
  """Parse a complex literal such as `5e5-2.4e4j`."""
  try:
    return complex(text.replace(' ', ''))
  except ValueError:
    raise argparse.ArgumentTypeError(
      f'{text!r} is not a complex number; write it like 5e5-2.4e4j') from None


def _add_pseudomode_arguments(parser: argparse.ArgumentParser) -> None:
  parser.add_argument('--at', type=_complex_arg, action='append', default=None,
                      metavar='Z', required=True, dest='at',
                      help='Complex point to extract a mode at, e.g. 5e5-2.4e4j. '
                           'Repeat for several; they share one load of the '
                           'operator.')

  out = parser.add_argument_group('output')
  out.add_argument('--phases', type=int, default=1,
                   help='Restart files per mode (default 1). One uses the phase '
                        'carrying the most amplitude; more sweep the phase, so '
                        'the directory reads back as an animation.')
  out.add_argument('--mode-dir', type=str, default=DEFAULT_MODE_DIR,
                   help=f'Subdirectory of --output-dir for the restart files '
                        f'(default {DEFAULT_MODE_DIR}).')
  out.add_argument('--mode-tol', type=float, default=None,
                   help=f'ARPACK tolerance for the mode (default '
                        f'{DEFAULT_MODE_TOL:g}). Tighter than sampling uses, '
                        f'because the vector converges more slowly than the '
                        f'value.')

  op = parser.add_argument_group('operator')
  op.add_argument('--jacobian', type=str, default='./lin_ops.h5',
                  help='HDF5 file holding the /jacobian matrix. Needed for the '
                       'field-block reduction mapping even on a cache hit.')
  op.add_argument('--massmat', type=str, default='./mass_mat.h5',
                  help='HDF5 file holding the /massmat matrix.')
  op.add_argument('--timestep', type=float, default=None,
                  help='Timestep of the implicit solve that produced the '
                       'Jacobian. Only used to recover the generator L from '
                       'J = M + dt*K; it must equal dt in the input deck, and '
                       'any other value is rejected.')
  op.add_argument('--cache-dir', type=str, default='.',
                  help='Directory holding the operator and Schur caches. A run '
                       'whose Schur factor predates the vector cache has to redo '
                       'the factorisation, since Z cannot be recovered from T.')
  op.add_argument('--output-dir', type=str, default='pseudospectrum',
                  help='Directory the modes and their metadata are written to.')
  op.add_argument('--run-tag', type=str, default='',
                  help='Batch-level run identifier for metadata tracking.')
  op.add_argument('--case-tag', type=str, default='',
                  help='Case identifier for metadata tracking.')


def _add_kreiss_arguments(parser: argparse.ArgumentParser) -> None:
  search = parser.add_argument_group('search')
  search.add_argument('--axis-points', type=int, default=DEFAULT_AXIS_POINTS,
                      help=f'Log-spaced points on the positive real axis before '
                           f'refinement (default {DEFAULT_AXIS_POINTS}).')
  search.add_argument('--offaxis-x', type=int, default=DEFAULT_OFFAXIS_X,
                      help=f'Columns of the off-axis check grid, log-spaced in Re z '
                           f'(default {DEFAULT_OFFAXIS_X}).')
  search.add_argument('--offaxis-y', type=int, default=DEFAULT_OFFAXIS_Y,
                      help=f'Rows of the off-axis check grid, log-spaced in Im z '
                           f'(default {DEFAULT_OFFAXIS_Y}).')
  search.add_argument('--kreiss-tol', type=float, default=None,
                      help=f'ARPACK tolerance for the refinement steps (default '
                           f'{DEFAULT_MODE_TOL:g}).')
  search.add_argument('--nprocs', type=int, default=128, help='Worker process count.')

  op = parser.add_argument_group('operator')
  op.add_argument('--jacobian', type=str, default='./lin_ops.h5',
                  help='HDF5 file holding the /jacobian matrix.')
  op.add_argument('--massmat', type=str, default='./mass_mat.h5',
                  help='HDF5 file holding the /massmat matrix.')
  op.add_argument('--timestep', type=float, default=None,
                  help='Timestep of the implicit solve that produced the '
                       'Jacobian; it must equal dt in the input deck.')
  op.add_argument('--cache-dir', type=str, default='.',
                  help='Directory holding the generator and Schur caches.')
  op.add_argument('--output-dir', type=str, default='pseudospectrum',
                  help='Directory kreiss.json is written to.')
  op.add_argument('--run-tag', type=str, default='',
                  help='Batch-level run identifier for metadata tracking.')
  op.add_argument('--case-tag', type=str, default='',
                  help='Case identifier for metadata tracking.')


def _add_flux_arguments(parser: argparse.ArgumentParser) -> None:
  obs = parser.add_argument_group('observable')
  obs.add_argument('--harmonic', type=int, default=1,
                   help='Fourier harmonic m of the sheet flux, k = 2 pi m / L_x (default 1).')
  obs.add_argument('--sheet-z', type=float, default=0.0,
                   help='The line z the flux is measured on [m] (default 0, the sheet). '
                        'It must be a line of element edges.')
  obs.add_argument('--mesh-file', type=str, default=DEFAULT_MESH_FILE,
                   help=f'OFT 2D plot file whose plotting mesh places each degree of '
                        f'freedom (default {DEFAULT_MESH_FILE}, written by the '
                        f'export run).')

  times = parser.add_argument_group('times, in Alfven times from the deck')
  times.add_argument('--target-tau', type=float, action='append', default=None,
                     metavar='T', dest='target_tau',
                     help='Build the flux-optimal seed for this time. Repeat for several; '
                          'omit to compute only the gain curve.')
  times.add_argument('--curve-tau-min', type=float, default=DEFAULT_CURVE_TAU_MIN,
                     help=f'Start of the log-spaced gain curve G(t) (default '
                          f'{DEFAULT_CURVE_TAU_MIN:g}).')
  times.add_argument('--curve-tau-max', type=float, default=DEFAULT_CURVE_TAU_MAX,
                     help=f'End of the gain curve (default {DEFAULT_CURVE_TAU_MAX:g}).')
  times.add_argument('--curve-points', type=int, default=DEFAULT_CURVE_POINTS,
                     help=f'Points on the gain curve (default {DEFAULT_CURVE_POINTS}).')

  op = parser.add_argument_group('operator')
  op.add_argument('--jacobian', type=str, default='./lin_ops.h5',
                  help='HDF5 file holding the /jacobian matrix.')
  op.add_argument('--massmat', type=str, default='./mass_mat.h5',
                  help='HDF5 file holding the /massmat matrix; its local-to-global map '
                       'also places the plot points.')
  op.add_argument('--timestep', type=float, default=None,
                  help='Timestep of the implicit solve that produced the '
                       'Jacobian; it must equal dt in the input deck.')
  op.add_argument('--cache-dir', type=str, default='.',
                  help='Directory holding the generator and Schur caches. The seeds '
                       'need the Schur vectors.')
  op.add_argument('--output-dir', type=str, default='flux',
                  help='Directory flux.json, the curves and the seed restarts go to.')
  op.add_argument('--run-tag', type=str, default='',
                  help='Batch-level run identifier for metadata tracking.')
  op.add_argument('--case-tag', type=str, default='',
                  help='Case identifier for metadata tracking.')


def _add_optimal_arguments(parser: argparse.ArgumentParser) -> None:
  target = parser.add_argument_group('objective')
  target.add_argument('--target-tau', type=float, required=True,
                      help='Time at which the perturbation energy is maximised, in Alfven '
                           'times from the deck. Rounded to a whole number of --advance-dt '
                           'steps; the time reached is recorded.')
  target.add_argument('--amplitude', type=float, required=True,
                      help='Size of the initial perturbation in the scaled L2 norm. The '
                           'linear limit is amplitude -> 0.')
  target.add_argument('--advance-dt', type=float, required=True,
                      help='Timestep of the nonlinear backward-Euler advance [s]. Fixed; '
                           'it never adapts, so every evaluation takes the same steps.')

  ascent = parser.add_argument_group('ascent')
  ascent.add_argument('--max-iterations', type=int, default=DEFAULT_OPT_MAX_ITERATIONS,
                      help=f'Gradient evaluations at most (default {DEFAULT_OPT_MAX_ITERATIONS}); '
                           f'each costs one adjoint run plus at least one forward run.')
  ascent.add_argument('--tolerance', type=float, default=DEFAULT_OPT_TOLERANCE,
                      help=f'Stop when |g_t|/|g|, the sine of the angle between the control '
                           f'and its gradient, falls below this '
                           f'(default {DEFAULT_OPT_TOLERANCE:g}).')
  ascent.add_argument('--initial-angle', type=float, default=DEFAULT_OPT_INITIAL_ANGLE,
                      help=f'First rotation on the sphere of initial conditions [rad] '
                           f'(default {DEFAULT_OPT_INITIAL_ANGLE:g}); adapted after each step.')
  ascent.add_argument('--start', choices=OPTIMAL_STARTS, default='linear',
                      help='Start from the linear optimal of the same steps (default) or '
                           'from a random control.')
  ascent.add_argument('--random-seed', type=int, default=None,
                      help='Seed of the random start (default 0); only with --start random.')
  ascent.add_argument('--steepest', action='store_true',
                      help='Plain steepest ascent instead of conjugate directions.')
  ascent.add_argument('--state-floor', type=float, default=0.0,
                      help='Reject any run in which density or temperature falls below this '
                           'fraction of its equilibrium minimum, at any step (default 0, off). '
                           'Large amplitudes can otherwise drive the low-density wings '
                           'towards vacuum.')

  model = parser.add_argument_group('nonlinear model')
  model.add_argument('--equilibrium', type=str, default=DEFAULT_EQUILIBRIUM,
                     help=f'Restart file holding the full unperturbed state (default '
                          f'{DEFAULT_EQUILIBRIUM}, written by the export run).')
  model.add_argument('--xml-file', type=str, default='',
                     help='XML preconditioner definition (default: oft_in.xml beside the deck).')
  model.add_argument('--newton-tol', type=float, default=DEFAULT_NEWTON_TOL,
                     help=f'Absolute Newton tolerance of every step '
                          f'(default {DEFAULT_NEWTON_TOL:g}).')
  model.add_argument('--model-threads', type=int, default=DEFAULT_MODEL_THREADS,
                     help=f'OpenMP threads of the in-process model (default '
                          f'{DEFAULT_MODEL_THREADS}). The run is one process, so this is '
                          f'its core count.')

  op = parser.add_argument_group('operator')
  op.add_argument('--jacobian', type=str, default='./lin_ops.h5',
                  help='HDF5 file holding the /jacobian matrix; its deck builds the model.')
  op.add_argument('--massmat', type=str, default='./mass_mat.h5',
                  help='HDF5 file holding the /massmat matrix.')
  op.add_argument('--timestep', type=float, default=None,
                  help='Timestep of the implicit solve that produced the '
                       'Jacobian; it must equal dt in the input deck.')
  op.add_argument('--cache-dir', type=str, default='.',
                  help='Directory holding the generator and Schur caches. The control '
                       'space needs the Schur vectors.')
  op.add_argument('--output-dir', type=str, default='optimal',
                  help='Directory optimal.json, the arrays and the seed restarts go to.')
  op.add_argument('--run-tag', type=str, default='',
                  help='Batch-level run identifier for metadata tracking.')
  op.add_argument('--case-tag', type=str, default='',
                  help='Case identifier for metadata tracking.')


def _add_plot_arguments(parser: argparse.ArgumentParser) -> None:
  parser.add_argument('--output-dir', type=str, default='pseudospectrum',
                      help='Directory holding a finished run to render.')
  parser.add_argument('--plot-name', type=str, default='pseudoplot_default.html',
                      help='Base filename; _heatmap and _contours are derived from it.')
  parser.add_argument('--levels', type=float, nargs='+', default=None,
                      help='Explicit contour levels. Overrides --nlevels and '
                           '--min-level, which may not be given alongside it.')
  parser.add_argument('--nlevels', type=int, default=None,
                      help='Number of contour levels (default 16).')
  parser.add_argument('--min-level', type=float, default=None,
                      help='Minimum contour level (default 1e-7).')
  parser.add_argument('--plot-mesh', type=int, default=400,
                      help='Mesh resolution the heatmap interpolates onto. Contours '
                           'are drawn from the samples themselves and ignore this.')
  parser.add_argument('--plot-inline-js', action='store_true',
                      help='Embed plotly.js rather than linking the CDN, so the page '
                           'renders on a machine without network access.')


def build_parser() -> argparse.ArgumentParser:
  """Build the `nonmodal` argument parser."""
  parser = argparse.ArgumentParser(
    prog='nonmodal',
    description='Nonmodal (pseudospectral) stability diagnostics.')
  sub = parser.add_subparsers(dest='command', required=True)
  run = sub.add_parser('run', help='Sample a pseudospectrum.')
  _add_run_arguments(run)
  _add_plot_arguments(sub.add_parser('plot', help='Render a finished run.'))
  pseudomode = sub.add_parser('pseudomode', help='Extract pseudomodes as restart files.')
  _add_pseudomode_arguments(pseudomode)
  kreiss = sub.add_parser('kreiss', help='Bound the Kreiss constant, and so transient growth.')
  _add_kreiss_arguments(kreiss)
  flux = sub.add_parser(
    'flux', help='Initial conditions that maximise reconnected flux at given times.')
  _add_flux_arguments(flux)
  optimal = sub.add_parser(
    'optimal', help='Nonlinear initial condition that maximises energy growth.')
  _add_optimal_arguments(optimal)
  for compute in (run, pseudomode, kreiss, flux, optimal):
    _add_subspace_arguments(compute)
  return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  """Parse command line arguments."""
  return build_parser().parse_args(argv)


def _point_source(args: argparse.Namespace) -> PointSource:
  """Choose where to sample from: always the spectrum, or a supplied point set."""
  # The region is always the spectrum's; --grid-npy supplies a foreign set.
  if args.grid_npy:
    # That set fixes region and resolution, so the lattice flags are inert.
    inert = [
      flag for flag, given in (
        ('--grid-nx', args.grid_nx != DEFAULT_GRID_NX),
        ('--grid-ny', args.grid_ny != DEFAULT_GRID_NY),
        ('--bounds-pad', args.bounds_pad != DEFAULT_BOUNDS_PAD))
      if given
    ]
    if inert:
      raise ValueError(
        f'--grid-npy supplies the sample points, so {", ".join(inert)} '
        'would have no effect')
    return FileSource(args.grid_npy)

  return SpectrumSource(args.grid_nx, args.grid_ny, pad=args.bounds_pad)


def run_config_from_args(args: argparse.Namespace) -> RunConfig:
  """Resolve parsed arguments into a `RunConfig`."""
  stiffmat, cutoff, all_modes = _subspace_args(args)
  source = _point_source(args)

  if args.refine_points > 0 and isinstance(source, FileSource):
    raise ValueError(
      '--refine-points needs a lattice to grow from; it cannot refine the '
      'fixed point set given by --grid-npy')
  if args.refine_points < 1 and args.refine_rounds != DEFAULT_REFINE_ROUNDS:
    raise ValueError(
      '--refine-rounds only divides up --refine-points, which is 0, so it '
      'would have no effect')

  return RunConfig(
    source=source,
    jacobian=args.jacobian,
    massmat=args.massmat,
    cache_dir=args.cache_dir,
    output_dir=args.output_dir,
    nprocs=args.nprocs,
    refine_points=args.refine_points,
    refine_rounds=args.refine_rounds,
    force_full_plane=args.no_half_plane,
    timestep=DEFAULT_TIMESTEP if args.timestep is None else args.timestep,
    n_eigvecs=DEFAULT_N_EIGVECS if args.n_eigvecs is None else args.n_eigvecs,
    run_tag=args.run_tag,
    case_tag=args.case_tag,
    stiffmat=stiffmat,
    resolution_cutoff=cutoff,
    all_modes=all_modes)


def plot_config_from_args(args: argparse.Namespace) -> PlotConfig:
  """Resolve parsed arguments into a `PlotConfig`."""
  if args.levels is not None:
    clashing = [
      flag for flag, value in (('--nlevels', args.nlevels),
                               ('--min-level', args.min_level))
      if value is not None
    ]
    if clashing:
      raise ValueError(
        f'--levels sets the contour levels directly, so {", ".join(clashing)} '
        'would have no effect')

  return PlotConfig(
    output_dir=args.output_dir,
    plot_name=args.plot_name,
    nlevels=DEFAULT_NLEVELS if args.nlevels is None else args.nlevels,
    min_level=DEFAULT_MIN_LEVEL if args.min_level is None else args.min_level,
    mesh=args.plot_mesh,
    inline_js=args.plot_inline_js,
    levels=tuple(args.levels) if args.levels else ())


def pseudomode_config_from_args(args: argparse.Namespace) -> PseudomodeConfig:
  """Resolve parsed arguments into a `PseudomodeConfig`."""
  stiffmat, cutoff, all_modes = _subspace_args(args)
  return PseudomodeConfig(
    points=tuple(args.at) if args.at else (),
    jacobian=args.jacobian,
    massmat=args.massmat,
    cache_dir=args.cache_dir,
    output_dir=args.output_dir,
    mode_dir=args.mode_dir,
    phases=args.phases,
    tol=DEFAULT_MODE_TOL if args.mode_tol is None else args.mode_tol,
    timestep=DEFAULT_TIMESTEP if args.timestep is None else args.timestep,
    run_tag=args.run_tag,
    case_tag=args.case_tag,
    stiffmat=stiffmat,
    resolution_cutoff=cutoff,
    all_modes=all_modes)


def kreiss_config_from_args(args: argparse.Namespace) -> KreissConfig:
  """Resolve parsed arguments into a `KreissConfig`."""
  stiffmat, cutoff, all_modes = _subspace_args(args)
  return KreissConfig(
    jacobian=args.jacobian,
    massmat=args.massmat,
    cache_dir=args.cache_dir,
    output_dir=args.output_dir,
    axis_points=args.axis_points,
    offaxis_x=args.offaxis_x,
    offaxis_y=args.offaxis_y,
    nprocs=args.nprocs,
    tol=DEFAULT_MODE_TOL if args.kreiss_tol is None else args.kreiss_tol,
    timestep=DEFAULT_TIMESTEP if args.timestep is None else args.timestep,
    run_tag=args.run_tag,
    case_tag=args.case_tag,
    stiffmat=stiffmat,
    resolution_cutoff=cutoff,
    all_modes=all_modes)


def flux_config_from_args(args: argparse.Namespace) -> FluxConfig:
  """Resolve parsed arguments into a `FluxConfig`."""
  stiffmat, cutoff, all_modes = _subspace_args(args)
  return FluxConfig(
    targets_tau=tuple(args.target_tau) if args.target_tau else (),
    curve_tau_min=args.curve_tau_min,
    curve_tau_max=args.curve_tau_max,
    curve_points=args.curve_points,
    harmonic=args.harmonic,
    sheet_z=args.sheet_z,
    mesh_file=args.mesh_file,
    jacobian=args.jacobian,
    massmat=args.massmat,
    cache_dir=args.cache_dir,
    output_dir=args.output_dir,
    timestep=DEFAULT_TIMESTEP if args.timestep is None else args.timestep,
    run_tag=args.run_tag,
    case_tag=args.case_tag,
    stiffmat=stiffmat,
    resolution_cutoff=cutoff,
    all_modes=all_modes)


def optimal_config_from_args(args: argparse.Namespace) -> OptimalConfig:
  """Resolve parsed arguments into an `OptimalConfig`."""
  stiffmat, cutoff, all_modes = _subspace_args(args)
  if args.random_seed is not None and args.start != 'random':
    raise ValueError('--random-seed only seeds --start random, so it would have no effect')
  return OptimalConfig(
    target_tau=args.target_tau,
    amplitude=args.amplitude,
    advance_dt=args.advance_dt,
    max_iterations=args.max_iterations,
    tolerance=args.tolerance,
    initial_angle=args.initial_angle,
    start=args.start,
    random_seed=0 if args.random_seed is None else args.random_seed,
    conjugate=not args.steepest,
    state_floor=args.state_floor,
    newton_tol=args.newton_tol,
    model_threads=args.model_threads,
    equilibrium=args.equilibrium,
    xml_file=args.xml_file,
    jacobian=args.jacobian,
    massmat=args.massmat,
    cache_dir=args.cache_dir,
    output_dir=args.output_dir,
    timestep=DEFAULT_TIMESTEP if args.timestep is None else args.timestep,
    stiffmat=stiffmat,
    resolution_cutoff=cutoff,
    all_modes=all_modes,
    run_tag=args.run_tag,
    case_tag=args.case_tag)


def main(argv: list[str] | None = None) -> None:
  """CLI entry point."""
  args = parse_args(argv)
  if args.command == 'plot':
    plot_run(plot_config_from_args(args))
  elif args.command == 'pseudomode':
    pseudomode_run(pseudomode_config_from_args(args))
  elif args.command == 'kreiss':
    kreiss_run(kreiss_config_from_args(args))
  elif args.command == 'flux':
    flux_run(flux_config_from_args(args))
  elif args.command == 'optimal':
    optimal_run(optimal_config_from_args(args))
  else:
    run_pipeline(run_config_from_args(args))
