# Changelog

## Unreleased

- Added the distributed wrapper stack on the splitter protocol with an
  entry-gate architecture: the package root diverts non-zero ranks at import
  time (before any program code loads), so workers never execute master-side
  logic and user code carries zero rank branches; single-process runs get a
  neutral sentinel communicator and proceed unchanged.
  `Bases/Distribution/MPI/BaseMPI.py` defines the MPI-subset protocol
  (`BaseMPI`) with tensor and object channels on world-communicator
  semantics: comm-relative ranks and `MPI_Comm_split`-style
  `split(color, key)`. `mpi_init` performs the three-state initialization
  (reuse an initialized group / join on the complete launcher triple /
  sentinel), keeping every launcher-environment detail inside the Gloo
  backend (`GlooMPI`, which absorbs the legacy `_ensure_process_group`
  semantics and raises `NotImplementedError` for nested splits — group
  creation is a whole-main-group collective in torch); the rendezvous and
  operation timeout defaults to 15 minutes.
  The backend is chosen at this single entry — the `backend` argument or
  the `BUCTOOLKIT_MPI_BACKEND` environment variable (default `gloo`); no
  code outside `mpi_init` selects or knows the active backend.
  `Bases/Distribution/WorkerTasks/` carries the task layer: the public pure
  checker `check_construction_info` validates the envelope format,
  `BaseWorkerTask` is a pure holder of the self-contained envelope and the
  process-lifetime communicator (every construction decision belongs to
  the subclass); the package composition root binds the concrete task to
  the neutral gate through the `BUCTOOLKIT_WORKER_TASK` environment family
  (built-in keyword, or the `_FILE`/`_NAME` pair for a custom task). All
  BUCToolkit environment variables are centrally documented in the README.
  `_ScalablePygWrapper` hides all distribution inside
  `Energy`/`Grad`: rank 0 dispatches with an isend pipeline overlapping its
  local evaluation, collects status-before-tensors, and caches the paired
  raw forces so a matching `Grad` needs no communication; at construction it
  broadcasts the `construction_info` envelope — the model and evaluator
  module sources concatenated into one bare-code text, both class names in
  construction order, per-class data arguments, the heap (CPU state dict
  and round configuration), and the per-rank device list. Workers execute
  the source into a rank-determined, zero-seeded namespace and construct
  the classes in order, refilling dependency pointers (`ArgsPointer` /
  `KwargsPointer` — holes in `data` naming the instances each argument
  needs, optionally shaped by a picklable `preprocessing`) with the
  instances built so far, so the evaluator wraps the model without any
  instance riding the wire — then serve rounds
  through `_ScalablePygWrapper.slave_calc` and exit cleanly via
  `WorkerProcessExit`; a failed worker reports its traceback and rank 0
  fails fast at construction. `PygScalableSplitter`
  partitions one batch across flat rank-per-device ranks with a plain
  unit-capacity LPT and restores outputs by `index_copy_`. The
  `_BaseSplitter` note now scopes the `n_block` constructor convention to
  splitters instantiated by `make_block_wrapper`. The legacy scalable/mp/mt
  wrappers are unchanged.
- Unified the batch-splitter protocol behind a new `_BaseSplitter` abstract
  base class. `n_block` moved from `cut` into the splitter constructor: `cut`
  is now `cut(X, y, func_args=(), func_kwargs=None, batch_scatter=None, *,
  split_args=(), split_kwargs=None)`, and `make_block_wrapper` builds
  splitters as `splitter(n_block)`. `PygSplitter` takes the per-element
  `batch_scatter` from the caller (extracted from the leading PyG graph
  argument) and otherwise requires a tensor `graph.ptr`; it rejects an empty
  batch and cross-checks the resolved structure count against the graph. Both
  splitters reject non-positive `n_block` and commit block state only after a
  successful cut. Custom splitter classes must accept `n_block` and declare a
  matching `_SPLITTER_TYPE`; the regression fixtures were migrated.
- Changed the default `steplength_sheme` of `KrylovNewton` (and therefore the
  KRYLOV path of `StructureOptimization` and the CLI) from `trust_region` to
  `1d_trust_region`: a pure-1D two-branch trust region in which one exact HVP
  drives the step length (descent branch clamped by the rho-managed radius
  D1, escape branch by the inverse-Wolfe radius D2) and the displacement norm
  is hard-capped by the radius along the unit direction. The previous default
  remains selectable; the other schemes stay experimental.
- Added a library-level distributed multi-node PyG model wrapper
  (`Model_Wrapper_pyg_ScalableMultiDevice`) with a stateless remote evaluator
  entry point (`serve_distributed_evaluator`). Rank 0 keeps the complete graph
  and dispatch state, sends only per-node evaluation inputs over the native
  `torch.distributed` Gloo backend, and restores disjoint energy/force slices
  into its own buffers. The master device participates in inference unless
  available device memory is insufficient or the policy forces exclusion.
  The existing multi-device executor now accepts a single device and
  device-agnostic device lists with backend-aware synchronization and staging
  fallbacks. Both wrappers accept a `shared_attr` list (default
  `[pos_attr_name]`) to register per-step graph attributes such as `pos`,
  per-structure `cell`, and per-atom tensors with the same leading dimension as
  `X`; registered attributes are excluded from graph configuration caches and
  synchronized along the evaluation path.
- Changed the default `extra_krylov_dim` for `KrylovNewton` and
  `KrylovDynamics` from 1 to 0; extra positive-side Ritz modes remain
  available through the existing keyword argument.
- Fixed `KrylovNewton`/`KrylovDynamics` spectral modification so
  `spectra_cut_off` is used only as the replacement magnitude for wrong-sign
  Ritz values, while correctly signed normal values pass through unchanged and
  near-zero values keep the configured sign guards. Both methods now share the
  same modified spectrum.
- Added a Krylov-spectrum estimate of the unresolved-complement curvature
  (weighted Rayleigh quotient of the complement gradient projected onto the
  Ritz modes outside the resolved subspace) and used it in the Krylov
  trust-region and FIRE complement steps instead of a hard-coded unit curvature.
  Fixed the optional `line_newton` step to compute one scalar direction ratio
  per structure from an unnormalized HVP and to cap the actual displacement
  norm like Dimer, instead of clamping a component-wise ratio. The
  trust-region reduction ratio now uses squared gradient norms, matching the
  diagonal subproblem, and its radius update uses the stable multiplicative
  1.1 expansion and 0.5 shrink factors.
- Added a forward-difference `FiniteDiffHVP` scheme with cached center
  evaluations; `FindEigen`, `FindMinEigen`, `Dimer`, `KrylovNewton`, and
  `KrylovDynamics` now use it and accept `hvp_algo='center'|'forward'`. The
  `TRANSITION_STATE.HVP_ALGO` API/CLI option exposes the same choice and
  defaults to `forward`.
- Fixed the `FindEigen` logger to report the currently highest requested Ritz
  mode, and allowed `extra_krylov_dim=0` for Krylov searches; the
  `morse_index=0` combination warns and falls back to `extra_krylov_dim=1`.
- Added `CellOpt` (`BUCToolkit.BatchOptim.CellOpt`) for joint coordinate and
  cell optimization around existing `_BaseOpt` optimizers. It exposes `Cell`
  and `Stress` as dump/log quantities, accepts shared or per-structure
  fixed-cell masks, and rejects the ambiguous autograd fallback. The stress
  convention `sigma = -(1/V) dE/deps` at fixed fractional coordinates is now
  documented explicitly. Public export, documentation, finite-difference
  gradient, binary dump, and mask regressions were added. Also fixed the
  irregular-batch line-search scatter index used by held-sample optimizers.

## 1.1.0 (2026-12-16)

- Completed `DUMP_QUANTITIES`/`LOG_QUANTITIES` input and API wiring for every
  BaseMotion-backed task: `RELAXATION`, `NEB`, `MD`/`CMD`, and `MC` now accept
  the same selections as `TRANSITION_STATE`. All fields accept `null`/omission
  to use engine defaults (including MD/CMD constraint and Fixman fields), while
  `NEB` top-level values override matching `OPTIMIZER_CONFIGS` keys. Updated
  input stubs, templates, README, manuals, and regression coverage.
- `StructureOptimization` now selects `RELAXATION` or `TRANSITION_STATE` from
  the requested `mode` instead of dropping one section at construction, so
  `run(mode=...)`, `relax()`, and `ts()` dispatch independently. Unsupported or
  missing `ALGO` values now raise explicit field errors, and case-insensitive
  `ALGO` names are accepted.
- CLI TS direction data from `DISPDATA_PATH` or `FSDATA_PATH` is attached to
  the data attribute named by `TRANSITION_STATE.X_DIFF_ATTR` without treating
  `X_DIFF_ATTR` as an enable switch; when no direction source is provided the
  data is left untouched and the API uses its random-direction fallback.
- Updated the TS input templates with all supported `ALGO` choices and
  KRYLOV/KRYDYN parameters, and documented CLI TS direction sources and
  `X_DIFF_ATTR` attachment in the manual and examples. Added CLI/API
  regression coverage for all TS solvers and mode dispatch.
- Reworked Blue-Moon free-energy postprocessing: the mean force on the CV
  nodes is fitted with a weighted L2 Legendre expansion using all sample nodes
  and the existing `integral_weights` quadrature weights, then integrated
  analytically so `BlueMoonResult` exposes the continuous free-energy path via
  `make_fep(fit_order=-1)` and a uniformly resampled `(cv_grid, free_energy)`
  through `free_energy(n_points=50)`. The old node-wise cumulative
  `free_energy` array was removed.
- Reworked post-processing trajectory I/O for multi-batch dump files:
  `MDTrajectory` now reads every appended header/data segment independently
  through `read_dump_segments` instead of merging headers, retains each
  segment's own metadata and columns, and exposes per-segment layout. The
  three post-processing calculators loop over segments and return one result
  per independent batch as `List[Result]`, even for a single segment. Removed
  the pre-release `read_dump_arrays_old` API and inlined the uniform-segment
  merge into `read_dump_arrays`.
- Added global `N_BATCH_BLOCK` model-evaluation blocking: `make_block_wrapper`
  composites an ordinary `_BaseWrapper` with independent func/grad splitters
  (`RegularSplitter` and `PygSplitter`) and selects paired or independent blocked
  subclasses by `_WRAPPER_TYPE`. PyG/DL wrappers evaluate Energy and Grad in
  one block loop and replay the cached full-batch gradient; generic wrappers
  evaluate Energy and Grad independently with their own args and kwargs.
  Splitter classes expose `_SPLITTER_TYPE`, `cut`, `push`,
  `is_output_completed`, `take_output(dim=0)`, and `reset()`; failed
  evaluations reset splitter and cache state. `PygSplitter` slices atom-flattened
  `X` using graph `batch`/`ptr` counts, and the wrapper restores the assembled
  gradient to the caller's `X` shape. Construction checks
  `_WRAPPER_TYPE`/`_SPLITTER_TYPE`. The `regular_splitter.py` and `pyg_splitter.py` presets are selected
  through top-level string keywords; `custom` loads splitter classes via
  `SPLITTER_FILE`/`SPLITTER_NAME` with paired file/name validation. Unsupported
  wrappers warn and continue unblocked, and inner wrappers whose Grad consumes
  y use the explicit `is_grad_func_contain_y` parameter of
  `make_block_wrapper`; the API integration passes `False`.
- Reworked constrained MD and NEB around one `ImageData`/`ImageDataLoader`
  data contract: the engines consume regular `(n_images, n_atom, 3)` image sets,
  the CLI builds them with `make_blue_moon_points`/`make_slow_growth_images`/
  `make_neb_points`/`make_custom_images`, and `N_IMAGES` is no longer read by
  the motion APIs.
- Blue-Moon final integration weights are now stored in the trajectory as the
  `integral_weights` column; `BlueMoonCalculator` reads that column or accepts
  explicit weights and no longer infers a rule from the CV path. The old
  `integration=` parameter, `segment_free_energy`, and preset auto-detection
  were removed.
- Added CLI-only `IMAGES_DATA_PATH_LIST`, `IMAGES_DATA_READER_KWARGS`, and
  `IMAGES_WEIGHTS` for explicit custom image sets, mutually exclusive with
  `FSDATA_PATH`/`FSDATA_READER_KWARGS`. Each path is one batch; weights may be
  a flat list reused for every batch or nested per batch, and batches with
  mismatched structure/weight counts or image counts are skipped with a
  warning instead of aborting the run.
- The central `main` MD and CMD tests now build samples with non-uniform masses:
  every atom is drawn with equal probability from the light, medium and heavy
  groups H / Al / Pd (a uniform draw split at 1/3 and 2/3). The equipartition
  standards use `k_B T <1/m>`, and the energy plots use the same sampled masses,
  so a missing or permuted mass factor can no longer hide behind a
  single-element system.
- Fixed the experimental `BaseConstr.christoffel_solver`. The constraint
  directional derivative no longer subtracts the batched target inside a vmapped
  per-sample call (which added a spurious batch axis), the mass-weighted normal
  basis is factorized at the current coordinates instead of a stale projection,
  and the Woodbury block is formed as `I + dt R^{-T} J' B`.
- Corrected the constraint-solver formulas in the English and Chinese README:
  the mass-weighted decomposition is `M^{-1/2} J^T = Q R`, the tangent-space
  projection carries the normal term of a time-dependent target, and the
  retraction is described as a Newton iteration in a fixed reference normal
  basis. Added the constrained geodesic (Christoffel) solver description.

- Constraint targets passed through `constr_val` must now be two-dimensional
  `(n_batch, n_constr)`. The single-row form `(1, n_constr)` is broadcast to
  every batch sample instead of being rejected, while a one-dimensional target
  is rejected because its single axis is ambiguous between "one value per
  constraint shared by the batch" and "one value per batch sample". Shape
  mismatch messages now report the expected and received shapes in the correct
  order, and `BaseConstr.initialize` restarts the constraint clock at zero so a
  reused component cannot inherit a stale trajectory time.
- Made `MACEDataLoader` build MACE neighbor graphs lazily in a bounded
  background prefetch queue, so MACE training memory is bounded by the buffer
  instead of the full data set. Task APIs inject the resolved `MODEL_CONFIG`
  automatically, and CLI MACE training keeps PyG data instead of eagerly
  converting every structure. `ISFSMACEDataLoader` remains for pre-converted
  static paired data; dynamic NEB/CMD runs continue to use
  `ISFSPyGDataLoader` so `MACEWrapper.forward` rebuilds graphs per batch.
- Exported `BiasedNVT` and `BiasedNVE`, and removed the package-level circular
  import in `BiasedMD.py`. Added regression coverage for external-potential MD
  and central-suite soft diagnostics for its equipartition and virial
  consistency; existing constrained-manifold checks are unchanged.

## 1.0.1 (2026-10-27)

- Added `KRYLOV` (`KrylovNewton`) and `KRYDYN` (`KrylovDynamics`) as
  `TRANSITION_STATE.ALGO` choices in `StructureOptimization`, including their
  eigen-solver, step-length, Morse-index, and spectral-cutoff parameters.
- Removed the unused `steplength_sheme` argument from `KrylovDynamics`, whose
  dynamics update does not use a Newton step-length scheme.
- Fixed `StructureOptimization.set_dimer_init_direction`, which now supplies the
  initial direction used by DIMER, KRYLOV, and KRYDYN runs.
- Exported `KrylovDynamics` from `BUCToolkit.BatchOptim` and synchronized the
  CLI input stub with the transition-state parameters.
- Updated the English and Chinese README, manual, examples, and the
  `StructureOptimization` docstring.
- Added `FSDATA_READER_KWARGS` and `DISP_DATA_READER_KWARGS` so the
  `FSDATA_PATH` and `DISPDATA_PATH` readers can be configured independently.
  `DATA_READER_KWARGS` now applies only to `DATA_PATH` and `VAL_SET_PATH` and
  is not inherited by the other data paths.

## 1.0.0 (2026-10-20)

The first stable release.

- Integrated constrained MD into the `NVE` and `NVT` engines as an optional
  constraint component. `ConstrNVE` and `ConstrNVT` remain as compatibility
  shells.
- Added optional Triton fused kernels for MD updates and thermostats, with an
  automatic eager fallback when Triton is unavailable.
- Raised the minimum supported PyTorch version to 2.5.1.
- Added a lightweight CPU GitHub Actions CI pipeline, pytest configuration, and
  regression coverage for constrained MD, free-energy calculations, and
  optional dependencies.
- Added CPU/GPU dual-device checks for the free-energy regression and isolated
  Torch Dynamo compilation state between regression tests.
- Renamed the short CLI alias `bckt` to `bct`; the main `buctoolkit` command is
  unchanged.
- Marked the `--test profile` mode as temporarily unavailable because the
  profiler perturbs CUDA-graph replay and the asynchronous custom kernels.
- Added README-based PyPI long-description metadata and updated the release
  documentation.
