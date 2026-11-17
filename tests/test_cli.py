"""Argument parsing, config resolution, and validation."""

import pytest

from nonmodal.cli import (
  flux_config_from_args,
  kreiss_config_from_args,
  optimal_config_from_args,
  parse_args,
  plot_config_from_args,
  pseudomode_config_from_args,
  run_config_from_args,
)
from nonmodal.config import (
  DEFAULT_CURVE_POINTS,
  DEFAULT_CURVE_TAU_MAX,
  DEFAULT_CURVE_TAU_MIN,
  DEFAULT_EQUILIBRIUM,
  DEFAULT_MESH_FILE,
  DEFAULT_MODEL_THREADS,
  DEFAULT_NEWTON_TOL,
  DEFAULT_OPT_INITIAL_ANGLE,
  DEFAULT_OPT_MAX_ITERATIONS,
  DEFAULT_OPT_TOLERANCE,
  FluxConfig,
  KreissConfig,
  OptimalConfig,
  PlotConfig,
  PseudomodeConfig,
  RunConfig,
)
from nonmodal.kreiss import DEFAULT_AXIS_POINTS, DEFAULT_OFFAXIS_X, DEFAULT_OFFAXIS_Y
from nonmodal.pseudospectrum import DEFAULT_MODE_TOL
from nonmodal.resolution import DEFAULT_RESOLUTION_CUTOFF
from nonmodal.sampling import (
  DEFAULT_GRID_NX,
  DEFAULT_GRID_NY,
  FileSource,
  SpectrumSource,
)


def _run(*extra: str) -> RunConfig:
  return run_config_from_args(parse_args(['run', *extra]))


def test_subcommand_is_required() -> None:
  with pytest.raises(SystemExit):
    parse_args([])


def test_run_defaults_are_fully_resolved() -> None:
  config = _run()
  assert isinstance(config, RunConfig)
  assert config.jacobian == './lin_ops.h5'
  assert config.massmat == './mass_mat.h5'
  assert config.cache_dir == '.'
  assert config.refine_points == 0  # refinement is opt-in
  assert config.force_full_plane is False
  # Nothing on a resolved config is None.
  assert all(getattr(config, f) is not None for f in config.__dataclass_fields__)


def test_the_region_always_comes_from_the_spectrum() -> None:
  """The sampled region is always inferred from the spectrum."""
  source = _run().source
  assert isinstance(source, SpectrumSource)
  assert source.pad == pytest.approx(0.3)
  assert (source.nx, source.ny) == (DEFAULT_GRID_NX, DEFAULT_GRID_NY)
  # ny is odd so the real axis is a lattice row with even spacing either side.
  assert DEFAULT_GRID_NY % 2 == 1


@pytest.mark.parametrize('flag', ['--real-min', '--real-max', '--imag-min',
                                  '--imag-max', '--grid-points'])
def test_removed_flags_are_gone(flag: str) -> None:
  with pytest.raises(SystemExit):
    parse_args(['run', flag, '1'])


def test_grid_dimensions_are_explicit() -> None:
  source = _run('--grid-nx', '32', '--grid-ny', '8').source
  assert (source.nx, source.ny) == (32, 8)
  assert source.n_points == 256


def test_bounds_pad_is_tunable() -> None:
  assert _run('--bounds-pad', '0.75').source.pad == pytest.approx(0.75)


def test_grid_npy_becomes_a_file_source() -> None:
  config = _run('--grid-npy', 'grid.npy')
  assert isinstance(config.source, FileSource)
  assert config.source.path == 'grid.npy'


def test_operator_tunables_reach_the_config() -> None:
  config = _run('--timestep', '2.5e-6', '--n-eigvecs', '12',
                '--refine-points', '500', '--refine-rounds', '3')
  assert config.timestep == pytest.approx(2.5e-6)
  assert config.n_eigvecs == 12
  assert config.refine_points == 500
  assert config.refine_rounds == 3


@pytest.mark.parametrize(
  ('flags', 'message'),
  [
    (['--nprocs', '0'], 'nprocs must be >= 1'),
    (['--grid-nx', '0'], 'grid-nx and grid-ny must be >= 1'),
    (['--refine-points', '-1'], 'refine-points must be >= 0'),
    (['--refine-points', '10', '--refine-rounds', '0'], 'refine-rounds must be >= 1'),
    (['--bounds-pad', '-0.1'], 'bounds-pad must be >= 0'),
  ],
)
def test_rejects_out_of_range_values(flags: list[str], message: str) -> None:
  with pytest.raises(ValueError, match=message):
    _run(*flags)


def test_no_half_plane_forces_full_sampling() -> None:
  assert _run('--no-half-plane').force_full_plane is True


@pytest.mark.parametrize(
  ('flags', 'message'),
  [
    (['--refine-points', '100'], 'cannot refine the fixed point set'),
    (['--grid-nx', '8'], 'would have no effect'),
    (['--bounds-pad', '0.9'], 'would have no effect'),
  ],
)
def test_flags_inert_under_grid_npy_are_rejected(
  flags: list[str], message: str
) -> None:
  """A flag that cannot take effect must fail loudly, not be ignored."""
  with pytest.raises(ValueError, match=message):
    _run('--grid-npy', 'g.npy', *flags)


def test_refine_rounds_without_points_is_rejected() -> None:
  """Rounds only divide up a budget; with no budget they do nothing."""
  with pytest.raises(ValueError, match='would have no effect'):
    _run('--refine-rounds', '8')


def test_plot_config_defaults() -> None:
  config = plot_config_from_args(parse_args(['plot']))
  assert isinstance(config, PlotConfig)
  assert config.output_dir == 'pseudospectrum'
  assert config.mesh == 400
  assert config.inline_js is False


def test_plot_config_flags() -> None:
  config = plot_config_from_args(parse_args(
    ['plot', '--output-dir', 'out', '--plot-mesh', '64', '--plot-inline-js']))
  assert config.output_dir == 'out'
  assert config.mesh == 64
  assert config.inline_js is True


@pytest.mark.parametrize(
  ('flags', 'message'),
  [
    (['--nlevels', '0'], 'nlevels must be >= 1'),
    (['--min-level', '0'], 'min-level must be positive'),
    (['--plot-mesh', '1'], 'plot-mesh must be >= 2'),
  ],
)
def test_plot_validation(flags: list[str], message: str) -> None:
  with pytest.raises(ValueError, match=message):
    plot_config_from_args(parse_args(['plot', *flags]))


def test_explicit_levels_reach_the_config() -> None:
  config = plot_config_from_args(
    parse_args(['plot', '--levels', '1e-6', '1e-4', '1e-2']))
  assert config.levels == (1e-6, 1e-4, 1e-2)


@pytest.mark.parametrize('clashing', [['--nlevels', '8'], ['--min-level', '1e-5']])
def test_levels_conflicts_with_the_flags_it_overrides(clashing: list[str]) -> None:
  args = parse_args(['plot', '--levels', '1e-6', '1e-4', *clashing])
  with pytest.raises(ValueError, match='would have no effect'):
    plot_config_from_args(args)


def _pseudomode(*extra: str) -> PseudomodeConfig:
  return pseudomode_config_from_args(parse_args(['pseudomode', *extra]))


def test_pseudomode_defaults_are_fully_resolved() -> None:
  config = _pseudomode('--at', '1+1j')
  assert isinstance(config, PseudomodeConfig)
  assert config.phases == 1
  assert config.mode_dir == 'pseudomodes'
  assert config.tol == pytest.approx(DEFAULT_MODE_TOL)
  assert all(getattr(config, f) is not None for f in config.__dataclass_fields__)


def test_explicit_points_are_parsed_and_repeatable() -> None:
  config = _pseudomode('--at', '5e5-2.4e4j', '--at', '-1+2j')
  assert config.points == (complex(5e5, -2.4e4), complex(-1, 2))


def test_at_least_one_point_is_required() -> None:
  with pytest.raises(SystemExit):
    parse_args(['pseudomode'])


def test_malformed_complex_point_is_rejected() -> None:
  with pytest.raises(SystemExit):
    parse_args(['pseudomode', '--at', 'not-a-number'])


@pytest.mark.parametrize(
  ('flags', 'message'),
  [
    (['--phases', '0'], 'phases must be >= 1'),
    (['--mode-tol', '0'], 'mode-tol must be positive'),
    (['--timestep', '-1'], 'timestep must be positive'),
  ],
)
def test_pseudomode_rejects_out_of_range_values(
  flags: list[str], message: str
) -> None:
  with pytest.raises(ValueError, match=message):
    _pseudomode('--at', '1+1j', *flags)


def test_pseudomode_output_flags_reach_the_config() -> None:
  config = _pseudomode(
    '--at', '1+1j', '--phases', '8', '--mode-dir', 'modes',
    '--mode-tol', '1e-10', '--cache-dir', 'cache', '--output-dir', 'out',
    '--jacobian', 'j.h5', '--massmat', 'm.h5', '--timestep', '2e-7',
    '--run-tag', 'r', '--case-tag', 'c')
  assert config.phases == 8
  assert config.mode_dir == 'modes'
  assert config.tol == pytest.approx(1e-10)
  assert (config.cache_dir, config.output_dir) == ('cache', 'out')
  assert (config.jacobian, config.massmat) == ('j.h5', 'm.h5')
  assert config.timestep == pytest.approx(2e-7)
  assert (config.run_tag, config.case_tag) == ('r', 'c')


def _kreiss(*extra: str) -> KreissConfig:
  return kreiss_config_from_args(parse_args(['kreiss', *extra]))


def test_kreiss_defaults_are_fully_resolved() -> None:
  config = _kreiss()
  assert isinstance(config, KreissConfig)
  assert config.axis_points == DEFAULT_AXIS_POINTS
  assert (config.offaxis_x, config.offaxis_y) == (DEFAULT_OFFAXIS_X, DEFAULT_OFFAXIS_Y)
  assert config.tol == pytest.approx(DEFAULT_MODE_TOL)
  assert all(getattr(config, f) is not None for f in config.__dataclass_fields__)


def test_every_kreiss_flag_reaches_its_field() -> None:
  config = _kreiss(
    '--axis-points', '32', '--offaxis-x', '10', '--offaxis-y', '6', '--kreiss-tol', '1e-9',
    '--nprocs', '8', '--jacobian', 'j.h5', '--massmat', 'm.h5', '--timestep', '2e-7',
    '--cache-dir', 'cache', '--output-dir', 'out', '--run-tag', 'r', '--case-tag', 'c')
  assert (config.axis_points, config.offaxis_x, config.offaxis_y) == (32, 10, 6)
  assert config.tol == pytest.approx(1e-9)
  assert config.nprocs == 8
  assert (config.jacobian, config.massmat) == ('j.h5', 'm.h5')
  assert config.timestep == pytest.approx(2e-7)
  assert (config.cache_dir, config.output_dir) == ('cache', 'out')
  assert (config.run_tag, config.case_tag) == ('r', 'c')


@pytest.mark.parametrize(
  ('flags', 'message'),
  [
    (['--axis-points', '2'], 'axis-points must be >= 3'),
    (['--offaxis-y', '1'], 'offaxis-x and offaxis-y must be >= 2'),
    (['--nprocs', '0'], 'nprocs must be >= 1'),
    (['--kreiss-tol', '0'], 'kreiss-tol must be positive'),
  ],
)
def test_kreiss_rejects_out_of_range_values(flags: list[str], message: str) -> None:
  with pytest.raises(ValueError, match=message):
    _kreiss(*flags)


# --- flux -----------------------------------------------------------------


def _flux(*extra: str) -> FluxConfig:
  return flux_config_from_args(parse_args(['flux', *extra]))


def test_flux_defaults_are_fully_resolved() -> None:
  config = _flux()
  assert config.targets_tau == ()
  assert (config.curve_tau_min, config.curve_tau_max, config.curve_points) == (
    DEFAULT_CURVE_TAU_MIN, DEFAULT_CURVE_TAU_MAX, DEFAULT_CURVE_POINTS)
  assert (config.harmonic, config.sheet_z) == (1, 0.0)
  assert config.mesh_file == DEFAULT_MESH_FILE
  assert config.output_dir == 'flux'
  assert all(getattr(config, f) is not None for f in config.__dataclass_fields__)


def test_every_flux_flag_reaches_its_field() -> None:
  config = _flux(
    '--target-tau', '10', '--target-tau', '30', '--curve-tau-min', '0.1',
    '--curve-tau-max', '50', '--curve-points', '11', '--harmonic', '2', '--sheet-z', '0.5',
    '--mesh-file', 'p.h5', '--jacobian', 'j.h5', '--massmat', 'm.h5', '--timestep', '2e-7',
    '--cache-dir', 'cache', '--output-dir', 'out', '--run-tag', 'r', '--case-tag', 'c')
  assert config.targets_tau == (10.0, 30.0)
  assert (config.curve_tau_min, config.curve_tau_max, config.curve_points) == (0.1, 50.0, 11)
  assert (config.harmonic, config.sheet_z, config.mesh_file) == (2, 0.5, 'p.h5')
  assert (config.jacobian, config.massmat) == ('j.h5', 'm.h5')
  assert config.timestep == pytest.approx(2e-7)
  assert (config.cache_dir, config.output_dir) == ('cache', 'out')
  assert (config.run_tag, config.case_tag) == ('r', 'c')


@pytest.mark.parametrize(
  ('flags', 'message'),
  [
    (['--target-tau', '0'], 'target-tau must be positive'),
    (['--curve-tau-min', '5', '--curve-tau-max', '5'], 'need 0 < curve-tau-min < curve-tau-max'),
    (['--curve-tau-min', '0'], 'need 0 < curve-tau-min < curve-tau-max'),
    (['--curve-points', '1'], 'curve-points must be >= 2'),
    (['--harmonic', '0'], 'harmonic must be >= 1'),
  ],
)
def test_flux_rejects_out_of_range_values(flags: list[str], message: str) -> None:
  with pytest.raises(ValueError, match=message):
    _flux(*flags)


# --- optimal --------------------------------------------------------------

_OPT_REQUIRED = ('--target-tau', '0.44', '--amplitude', '0.1', '--advance-dt', '6.79e-9')


def _optimal(*extra: str) -> OptimalConfig:
  return optimal_config_from_args(parse_args(['optimal', *_OPT_REQUIRED, *extra]))


def test_optimal_needs_target_amplitude_and_timestep() -> None:
  for missing in range(3):
    flags = [f for i, f in enumerate(_OPT_REQUIRED) if i // 2 != missing]
    with pytest.raises(SystemExit):
      parse_args(['optimal', *flags])


def test_optimal_defaults_are_fully_resolved() -> None:
  config = _optimal()
  assert (config.target_tau, config.amplitude, config.advance_dt) == (0.44, 0.1, 6.79e-9)
  assert config.max_iterations == DEFAULT_OPT_MAX_ITERATIONS
  assert config.tolerance == pytest.approx(DEFAULT_OPT_TOLERANCE)
  assert config.initial_angle == pytest.approx(DEFAULT_OPT_INITIAL_ANGLE)
  assert (config.start, config.random_seed, config.conjugate) == ('linear', 0, True)
  assert config.state_floor == 0.0
  assert config.newton_tol == pytest.approx(DEFAULT_NEWTON_TOL)
  assert config.model_threads == DEFAULT_MODEL_THREADS
  assert (config.equilibrium, config.xml_file) == (DEFAULT_EQUILIBRIUM, '')
  assert config.output_dir == 'optimal'
  assert all(getattr(config, f) is not None for f in config.__dataclass_fields__)


def test_every_optimal_flag_reaches_its_field() -> None:
  config = _optimal(
    '--max-iterations', '7', '--tolerance', '1e-4', '--initial-angle', '0.2',
    '--start', 'random', '--random-seed', '3', '--steepest', '--state-floor', '0.5',
    '--newton-tol', '1e-7',
    '--model-threads', '4', '--equilibrium', 'eq.rst', '--xml-file', 'x.xml',
    '--jacobian', 'j.h5', '--massmat', 'm.h5', '--timestep', '2e-7', '--cache-dir', 'cache',
    '--output-dir', 'out', '--run-tag', 'r', '--case-tag', 'c',
    '--stiffmat', 's.h5', '--resolution-cutoff', '0.2')
  assert (config.max_iterations, config.tolerance, config.initial_angle) == (7, 1e-4, 0.2)
  assert (config.start, config.random_seed, config.conjugate) == ('random', 3, False)
  assert (config.state_floor, config.newton_tol, config.model_threads) == (0.5, 1e-7, 4)
  assert (config.equilibrium, config.xml_file) == ('eq.rst', 'x.xml')
  assert (config.jacobian, config.massmat, config.timestep) == ('j.h5', 'm.h5', 2e-7)
  assert (config.cache_dir, config.output_dir) == ('cache', 'out')
  assert (config.run_tag, config.case_tag) == ('r', 'c')
  assert (config.stiffmat, config.resolution_cutoff, config.all_modes) == ('s.h5', 0.2, False)
  assert _optimal('--all-modes').all_modes


@pytest.mark.parametrize(
  ('flags', 'message'),
  [
    (['--target-tau', '0'], 'target-tau must be positive'),
    (['--amplitude', '-1'], 'amplitude must be positive'),
    (['--advance-dt', '0'], 'advance-dt must be positive'),
    (['--max-iterations', '-1'], 'max-iterations must be >= 0'),
    (['--tolerance', '0'], 'tolerance must be positive'),
    (['--initial-angle', '2'], r'initial-angle must be in \(0, pi/2\]'),
    (['--newton-tol', '0'], 'newton-tol must be positive'),
    (['--state-floor', '1'], r'state-floor must be in \[0, 1\)'),
    (['--model-threads', '0'], 'model-threads must be >= 1'),
  ],
)
def test_optimal_rejects_out_of_range_values(flags: list[str], message: str) -> None:
  with pytest.raises(ValueError, match=message):
    _optimal(*flags)


def test_random_seed_without_random_start_is_rejected() -> None:
  with pytest.raises(ValueError, match='--random-seed only seeds --start random'):
    _optimal('--random-seed', '1')


# --- subspace restriction ---------------------------------------------------


_COMPUTE = {
  'run': (_run, ()),
  'pseudomode': (lambda *a: pseudomode_config_from_args(parse_args(['pseudomode', *a])),
                 ('--at', '1+1j')),
  'kreiss': (_kreiss, ()),
  'flux': (_flux, ()),
  'optimal': (_optimal, ()),
}


@pytest.mark.parametrize('command', sorted(_COMPUTE))
def test_by_default_only_resolved_modes_are_analysed(command: str) -> None:
  build, base = _COMPUTE[command]
  config = build(*base)
  assert config.stiffmat == './stiff_mat.h5'
  assert config.resolution_cutoff == pytest.approx(DEFAULT_RESOLUTION_CUTOFF)
  assert config.all_modes is False


@pytest.mark.parametrize('command', sorted(_COMPUTE))
def test_subspace_flags_reach_every_compute_config(command: str) -> None:
  build, base = _COMPUTE[command]
  config = build(*base, '--stiffmat', 'k.h5', '--resolution-cutoff', '0.05')
  assert config.stiffmat == 'k.h5'
  assert config.resolution_cutoff == pytest.approx(0.05)
  assert build(*base, '--all-modes').all_modes is True


@pytest.mark.parametrize('command', sorted(_COMPUTE))
@pytest.mark.parametrize('flag', [('--stiffmat', 'k.h5'), ('--resolution-cutoff', '0.2')])
def test_restriction_flags_are_rejected_with_all_modes(command: str, flag: tuple[str, str]) -> None:
  build, base = _COMPUTE[command]
  with pytest.raises(ValueError, match=f'--all-modes.*{flag[0]}'):
    build(*base, '--all-modes', *flag)


@pytest.mark.parametrize('cutoff', ['0', '1.5', '-0.1'])
def test_resolution_cutoff_must_be_a_fraction(cutoff: str) -> None:
  with pytest.raises(ValueError, match=r'resolution-cutoff must be in \(0, 1\]'):
    _kreiss('--resolution-cutoff', cutoff)
