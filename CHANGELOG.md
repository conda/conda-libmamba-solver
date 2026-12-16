# Changelog

All notable changes to this project will be documented in this file.

> The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
> and this project adheres to [calendar versioning](https://calver.org/) in the `YY.M.MICRO`format.

<!--
Populate these categories as PRs are merged to `main`. When a release is cut,
copy to its corresponding section, deleting empty sections if any.
Remember to update the hyperlinks at the bottom.
--->

[//]: # (current developments)

## 26.12.0 (2026-12-16)

### Bug fixes

* Fall back to `repodata.json` when a channel does not provide the requested repodata file. (conda/conda#16664 via #1053)
* Keep `build_number=0` in `MatchSpec` fields passed to libmamba instead of silently dropping the field. (#1117 via #1118).
* Allow Python updates needed by requested packages while preserving Python's history constraints and keeping Python installed. (#1119 via #1120)

### Other

* Track offline solver and index benchmarks with Bencher instead of CodSpeed.
* Add Python 3.14 and 3.15 support. (#1133 via #1142)
* Pin `conda-lock` to 4 or newer in the test requirements. The 2.x builds vendor a lark that imports `sre_parse`, which Python 3.15 removed. (#1147 via #1149)

### Contributors

* @agriyakhetarpal
* @conda-bot
* @danyeaw
* @dependabot[bot]
* @jezdez
* @kenodegard
* @pre-commit-ci[bot]
* @travishathaway


## 26.10.1 (2026-10-29)

### Bug fixes

* Sort solver jobs in Python instead of having libsolv order them
  alphabetically, addressing `track_features` priority bug that could result in
  the wrong Python variant being chosen. (#1042)
* Skip the repeated last solver attempt when creating a new environment, which
  sent the same request and failed the same way again. (#1094)
* Fix an `UnboundLocalError` when `CONDA_LIBMAMBA_SOLVER_MAX_ATTEMPTS` is set
  and the target environment is empty. (#1094)
* Fix package metadata conversion with libmambapy versions that omit the unused
  `signatures` field. (#1098)

### Docs

* Document conda's `repodata_use_shards` setting in place of the removed
  `plugins.use_sharded_repodata` setting (#1106).

### Contributors

* @agriyakhetarpal
* @dholth
* @larsoner made their first contribution in https://github.com/conda/conda-libmamba-solver/pull/1094
* @jezdez
* @conda-bot
* @dependabot[bot]
* @pre-commit-ci[bot]



## 26.10.0 (2026-10-19)

### Enhancements

* Avoid loading every package record solely to detect conda-build solves or discover their local channels, when conda-build supplies a lazy index. (#1045 via #1044)

### Bug fixes

* Fix `conda update --all` so Python is updated within the current major.minor series (e.g. 3.13.9 → 3.13.14), matching classic solver behavior. (#1008 via #1009)
* Report all missing requested packages when parsing libmamba solver errors. (#1048)
* Avoid multiplying timestamps that are already in milliseconds when passing
  package records to libmamba. (#1071 via #1072)
* Preserve percent-encoded credentials and query parameters in package download URLs. (#1083 via #1084)
* Constrain `certifi` and `ca-certificates` to `>=2026.10.19` in the upstream
  conda recipe to use refreshed CA bundles following the eMudhra root distrust.

### Deprecations

* Require `conda >=26.7.1` and `libmambapy >=2.3.2`. Keep excluding
  `libmambapy 2.6.2`.

### Other

* Replace the remote mirror regression test with a local test that verifies installed-prefix metadata cannot cause the solver to fetch an unconfigured channel. (#1027)
* Keep Python 3.10 test coverage against conda 26.9.0 and run conda main tests with Python 3.11 or newer. (#1086)
* Fix `test_pytorch_gpu` by installing the `nvidia-virtual-packages` conda plugin and setting `CONDA_OVERRIDE_CUDA_ARCH`, since recent conda-forge CUDA builds require the `__cuda_arch` virtual package. (#1086)
* Add a GitHub workflow to run the
  [pytest-conda-solvers](https://github.com/conda-incubator/pytest-conda-solvers/)
  test suite. (#999 via #1035)
* Run the solver test suites natively on Windows ARM64 with Python 3.14. (conda/conda#16540 via #1047)

### Contributors

* @danyeaw
* @dholth
* @jezdez
* @kenodegard
* @paperbenni made their first contribution in https://github.com/conda/conda-libmamba-solver/pull/1044
* @soapy1
* @conda-bot
* @dependabot[bot]
* @pre-commit-ci[bot]



## 26.7.0 (2026-07-14)

### Enhancements

* Cache `SolverInputState.installed` for the lifetime of a single solve. `conda install`, `conda update`, and `conda remove` against large environments (thousands of packages) are now dramatically faster: a 50,000-record prefix that previously timed out after 5+ minutes completes in ~10 s. (#921)
* Suggest updating conda with `conda self` if conda self plugin is installed. (#993)

### Bug fixes

* Enforce `run_constrained`/`constrains` entries that reference virtual packages
  (e.g. a `constrains` on `__cuda`). Virtual packages are now kept present
  at their detected version/build in solver requests, so the solver -- which runs
  with `allow_uninstall=True` -- cannot drop them to dodge such a constraint.
  `__cuda>=13` against a host providing `__cuda==12` was silently ignored.
  (conda/conda#10803 via #962)

### Contributors

* @carterbox made their first contribution in https://github.com/conda/conda-libmamba-solver/pull/962
* @jaimergp
* @jezdez
* @kenodegard
* @soapy1
* @conda-bot
* @dependabot[bot]
* @pre-commit-ci[bot]



## 26.6.0 (2026-06-30)

### Enhancements

* Add a new `build_repodata_subset: Callable | None` parameter to
`LibMambaSolver`, allowing `conda` to provide sharded repodata instead of
hosting the implementation in this project. The implementation in
`conda-libmamba-solver` has been removed. (#908)

### Bug fixes

* Fix an error when the verbosity level from conda is set higher than 4. (#948 via #949)
* Do not allow package downgrades when running `conda update` (#976)

### Deprecations

* Remove `requests`, `zstandard` dependencies; network access, shards are
  delegated to conda. (#812)
* Require `conda >=26.5` (#908)
* Remove `CONDA_PLUGINS_USE_SHARDED_REPODATA`/`plugins.use_sharded_repodata`
  setting. `conda` provides a `repodata_use_shards` (default True) setting
  instead. (#908)

### Docs

* Replace sharded repodata documentation with link to conda developer guide. (#974)

### Other

* Add `libmambapy != 2.6.2` to `run_constrained` dependencies. (#959)
* Enable infrastructure-managed Dependabot configuration via conda/infrastructure templates. (#969)
* Remove temporary CI workarounds that deselected upstream tests and stripped Anaconda auth/telemetry plugins from base. (#977)
* Replace the vendored `xprocess`-based HTTP test server with conda's `http_test_server` fixture. Isolate the token-in-`default_channels` test in a subprocess so its localhost channel URL no longer leaks into later tests' `default_channels`. (#978)

### Contributors

* @danyeaw
* @dholth
* @jaimergp
* @soapy1
* @conda-bot
* @dependabot[bot]
* @pre-commit-ci[bot]



## 26.4.2 (2026-05-13)

### Bug fixes

* Serialize sharded repodata cache access in a single thread. (#924)

### Contributors

* @danyeaw
* @dholth
* @travishathaway
* @conda-bot



## 26.4.1 (2026-05-01)

### Bug fixes

* Show the target platform instead of the host platform in the progress
  message during cross-platform lockfile export. (#911)
* Open the sharded repodata cache (`repodata_shards.db`) in WAL mode with a
  longer SQLite busy timeout, so the pipelined cache reader thread no longer
  races with the network writer thread and raises
  `sqlite3.OperationalError: database is locked`. Fall back to the default
  journal mode on filesystems where WAL is not supported. (#924)
* Fix `add_pip_as_python_dependency` not being honored when sharded repodata
  is enabled. (#918 via #929)

### Contributors

* @costajohnt made their first contribution in https://github.com/conda/conda-libmamba-solver/pull/911
* @danyeaw made their first contribution in https://github.com/conda/conda-libmamba-solver/pull/929
* @dholth
* @jezdez
* @conda-bot
* @pre-commit-ci[bot]



## 26.4.0 (2026-04-16)

### Enhancements

* Enable `use_sharded_repodata` by default. The solver will check for
  `repodata_shards.msgpack.zst` and use sharded repodata if it is present in at
  least one channel. Sharded repodata can be disabled with `conda config --set
  plugins.use_sharded_repodata false` or the environment variable
  `CONDA_PLUGINS_USE_SHARDED_REPODATA=0`. (#836)

### Bug fixes

* Improve timeout behavior when fetching shards. (#890)
* Fix race condition while reading shards index cache. (#890)

### Contributors

* @dholth
* @conda-bot
* @dependabot[bot]
* @pre-commit-ci[bot]



## 26.3.0 (2026-03-04)

### ✨ Special Announcement ✨

Following the preliminary support for fetching [CEP 16](https://conda.org/learn/ceps/cep-0016) sharded repodata in conda-libmamba-solver 25.11.0, this release marks this feature as ready to be used by a wider audience.

See below's 25.11.0 release for more information on how to enable it.

### Enhancements

* Add offline mode support for sharded repodata. When offline mode is enabled,
  the solver will use cached shards even if they are expired, and gracefully
  fall back to non-sharded repodata if no cache exists. Missing shards in
  offline mode return empty shards rather than failing. (#710)

### Bug fixes

* Remove `.tar.bz2` with matching `.conda`-format packages during shard
  traversal if `conda` is not in "use_only_tar_bz2" mode; needed as shards
  directly adds individual packages to the solver. (#710)
* Fall back to `repodata.json` path if no channel has
  `repodata_shards.msgpack.zst` instead of computing repodata subsets for
  monolithic channels. (#716)
* Ensure `track_features` fields are recorded properly in `conda-meta/*.json`. (#804 via #805)
* Remove sqlite3 sharded repodata cache and create another on error. (#823)
* Ensure that channel order is preserved when fetching data from shards. (#824 via #828)
* Explicitly close sqlite3 connections after shard traversal to avoid a Python
  3.13+ warning. (#843).
* Fall back to `repodata.json`, but don't mark shards as unavailable, unless we
  receive a 4xx error code besides 416. (#844)
* Use relative join on `s3://`-hosted `repodata_shards.msgpack.zst` and shards
  `base_url`, instead of truncating to just `base_url`. (#866)

### Docs

* Update documentation to reflect that the cudatoolkit/cpuonly issue has returned. (#815)

### Other

* Use lazy `PrefixData` getter to remove custom workaround for `conda` update checks. (#784 via #817)
* Refactor `LibMambaIndexHelper._channel_urls` to preserve arch/noarch in
  `Channel()` objects; simplify sharded channel handling. (#841)
* The `cpuonly` mutex no longer correctly prevents CUDA packages from being
  installed. For a time it appeared to work when non-cuda systems showed a
  virtual package `__cuda=0=0`, but with no `__cuda` package the mutex appears
  to no longer work. Reversing (#131 via #741)

### Contributors

* @dholth
* @jaimergp
* @jezdez
* @ryanskeith
* @soapy1
* @conda-bot
* @dependabot[bot]
* @pre-commit-ci[bot]



## 25.11.0 (2025-11-24)

### ✨ Special Announcement ✨

This release includes preliminary support for fetching [CEP 16](https://conda.org/learn/ceps/cep-0016) sharded repodata, a substantially more efficient way of distributing the necessary metadata to install packages in your environments.

You can try it by:

- Enabling it in your settings with `conda config --set plugins.use_sharded_repodata true`
- Setting this environment variable: `CONDA_PLUGINS_USE_SHARDED_REPODATA=1`

Note that sharded repodata requires that the target channels expose the necessary metadata too, so it will only work with CEP-16-ready deployments. `conda-libmamba-solver` will fallback to traditional (monolithic) repodata if not available, so you can mix sharded and non-sharded channels without problems.

### Enhancements

* Add experimental support for [CEP 16](https://conda.org/learn/ceps/cep-0016) sharded repodata. Enable it with `conda config --set plugins.use_sharded_repodata true` or `CONDA_PLUGINS_USE_SHARDED_REPODATA=1`. (#684, #695, #696, #715 via #722, #730, #748, #736, #756, #762)
  * When sharded repodata is enabled, the solver checks every channel for an index,
  `repodata_shards.msgpack.zst`, and re-checks every 7 days if not found. It builds a subset of
  repodata by recursively traversing the dependencies of all installed and requested packages,
  using shards to fetch only the package metadata that could possibly be part of the solution from
  each channel. This smaller amount of package metadata is sent to the solver. Sharded repodata can
  save a significant amount of bandwith, memory, and parse time when installing packages.
  * Cache shards in a sqlite database in `${CONDA_PREFIX}/pkgs/cache/repodata_shards.db`.
  * This implementation does not use shards for `conda search` or other repodata uses that do not
  include a solve.
* Add support for [CEP 17](https://conda.org/learn/ceps/cep-0017/) `python_site_packages_path`. (#560 via #628)
* Add new messaging for when `conda` is outdated, environment is [frozen](https://conda.org/learn/ceps/cep-0022/), and `conda-self` is installed. (#753 via #766)
* Add a codspeed benchmarking GitHub action and a few benchmarks. (#754 via #755)

### Bug fixes

* Constrain the torchvision version in `test_pytorch_gpu`. (#659 via #661)
* Correctly record channel platform in conda-meta record files. (#662 via #663)
* Import `CondaSolver` from its canonical location in `conda.plugins.types`. (#691)
* The `cpuonly` mutex now correctly prevents CUDA packages from being installed, matching classic solver behavior. (#131 via #741)

### Deprecations

* Replace deprecated `conda.core.index._supplement_index_with_system` with `conda.core.index.Index().system_packages`. (#654 via #655)
* Drop support for Python 3.9. (#747)

### Docs

* Update documentation to reflect that the cudatoolkit/cpuonly issue has been resolved for the libmamba solver. (#131)
* Document the [sharded repodata implementation](https://conda.github.io/conda-libmamba-solver/dev/sharded/). (#756, #745)

### Other

* Improve repository server in test suite. (#700)
* Add Python 3.13 to the CI matrix. (#747)
* Test osx-64 with `conda-forge`, and osx-arm64 with `defaults`, since Anaconda does not build osx-64 dependencies anymore. (#729, #747)

## Contributors

* @agriyakhetarpal made their first contribution in https://github.com/conda/conda-libmamba-solver/pull/741
* @dholth
* @jaimergp
* @jezdez
* @jjhelmus
* @kenodegard
* @stacynoland made their first contribution in https://github.com/conda/conda-libmamba-solver/pull/766
* @travishathaway



## 25.4.0 (2025-04-25)

### Enhancements

* Use `conda.reporters.get_spinner()` to support conda reporter plugins. (#641)

### Bug fixes

* Always percent-encode spaces in `file://` channel URLs. (#640)
* Fix a bug where auto-selection of GPU variants of `pytorch` and `torchvision` didn't work as expected. (#646 via #647)
* Avoid `libmamba` `MatchSpec` parsing errors by skipping nameless channel information in passed specs. (#645 via #648)

### Contributors

* @jaimergp



## 25.3.0 (2025-03-14)

### Bug fixes

* Fix issue with content trust post-solve hooks that prevented signatures from being verified when the solved package records didn't include subdir information in their channel metadata. (#616 via #617)
* Protect against `conda.base.context.context.restore_free_channel` deprecation by using `getattr`. (#629)
* Remove all packages with `--no-deps`, not just the last one to be analyzed. (#632)

### Docs

* Mention conda ecosystem's adaptation of `libsolv`. (#624)

### Contributors

* @jaimergp
* @jjerphan
* @kenodegard


## 25.1.1 (2025-01-24)

### Bug fixes

* Consider whether the full spec matches anything installed (not just name) when `--satisfied-skip-solve` is in use. (#605 via #606)

### Contributors

* @jaimergp



## 25.1.0 (2025-01-21)

### Bug fixes

* Fix dependency handling in `conda env update --prune`. (#595 via #596)
* Accept both `pathlib.Path()` and `str` for `LibMambaSolver()` prefix. (#586)

### Contributors

* @dholth
* @jaimergp



## 24.11.1 (2024-12-04)

### Bug fixes

* Ensure `PackageRecord` URLs are percent-decoded before passing them back to `conda`. (#583)

### Contributors

* @jaimergp



## 24.11.0 (2024-11-27)

🚀 This release ships compatibility for `libmamba 2.x`. It's a major rewrite! Make sure to check the changelog entry for `24.11.0rc` for more details.

### Bug fixes

* Load SOLV repodata cache in offline mode too. (#570)

### Contributors

* @jaimergp



## 24.11.0rc (2024-10-31)

### Enhancements

* Require `libmambapy` v2. This is a big refactor in `libmamba` internals, which also allowed us to remove a lot of code in `conda-libmamba-solver`. (#457)

### Deprecations

* `CONDA_LIBMAMBA_SOLVER_NO_CHANNELS_FROM_INSTALLED` has no effect anymore. Channels coming from installed packages are no longer added to the channel list. (#411 via #457)
* Removed `conda_libmamba_solver.state.BaseIndexHelper`. The base class is now `conda_libmamba_solver.index.IndexHelper`. (#457)
* Verbose logging in `libsolv` has a big overhead in `libmamba` v2, so we have disabled it by default (even if the user adds `-vvv` flags to the CLI). To opt-in, please set `CONDA_LIBMAMBA_SOLVER_DEBUG_LIBSOLV` to a truthy value. (#457)
* Python 3.8 is no longer supported. The minimum version is now 3.9. (#457)

### Contributors

* @jaimergp



## 24.9.0 (2024-09-25)

### Bug fixes

* Use `Solver` instance configuration to initialize the `libmamba` context without implicitly relying on the `conda` context settings. (#525)
* Fix conda-build compatibility regression where arch-specific outputs can't be found in the test phase if a `noarch` output was built first. (#531)

### Docs

* Add installation workarounds FAQ with conda-standalone. (#505 via #511)
* Update user guide to reflect conda-libmamba-solver being the default solver in conda. (#516 via #517)
* Include `mamba-org/mamba` as a required cloned repository for setting up a dev environment. (#528)

### Contributors

* @jaimergp
* @jjhelmus made their first contribution in https://github.com/conda/conda-libmamba-solver/pull/528
* @justmarkham made their first contribution in https://github.com/conda/conda-libmamba-solver/pull/510



## 24.7.0 (2024-07-17)

### Bug fixes

* Allow wildcards in package names for `conda remove` (e.g. `conda remove "python-*"`). (#434 via #435)
* Avoid duplicate channel listing when using channel-pinned specs like `channel::package`. (#449)
* Fix a performance regression where `.solv` repodata cache files were not being loaded when available. (#481 via #482)
* Do not ignore virtual packages as input specs. (#480 via #485)
* Pin `libmambapy <2` to defend against upcoming API changes. (#492)

### Docs

* Document development workflows with devcontainers. (#451)

### Other

* Add DevContainer configurations for local development workflows. (#451)

### Contributors

* @jaimergp
* @tl-hbk made their first contribution in https://github.com/conda/conda-libmamba-solver/pull/449
* @zklaus made their first contribution in https://github.com/conda/conda-libmamba-solver/pull/476



## 24.1.0 (2024-01-29)

### Enhancements

* Prioritize explicitly requested specs with stricter constraints over implicit ones or name-only specs (e.g. a CLI-specified `name=version=build` will be sent to the solver before CLI-specified `name=version` and `name`). This happens to fix #391. (#381)
* Load `pkgs_dirs` records when called in offline mode. (#396 via #423)

### Bug fixes

* Fix a regression introduced in #378, where certain solves would hard crash due to the given specs input order. (#391 via #381)
* Properly propagate customized local channels (conda-build workspaces). Requires `libmamba 1.5.6` or above. (#398 via #401)
* Do not raise an error if an unsupported `MatchSpec` field can be safely dropped instead. Currently ignoring `url`, `md5` and `sha256`. (#418 via #421, #427 via #429).
* Do not crash if a stateless repodata cache is accessed with `--offline` or `--use-index-cache`. (#396 via #423).

### Other

* Remove old `SolverOutputState.specs` preparation logic from `state.py`, which was no longer in use since 23.9.0. Instead, enumerate all known specs in a certain order (see Enhancements for details). This list is then consumed by `Solver._specs_to_tasks()` as usual. (#381)

### Contributors

* @isuruf made their first contribution in https://github.com/conda/conda-libmamba-solver/pull/401
* @jaimergp



## 23.12.0 (2023-12-12)

### Enhancements

* Add some boundary checks to `CONDA_LIBMAMBA_SOLVER_MAX_ATTEMPTS`. (#394, #403)

### Bug fixes

* Instantiate `IndexHelper` in offline mode for compatibility with conda-build. Otherwise
  the index can get out of sync during long build processes. (#386 via #395)

### Docs

* Use new conda-sphinx-theme for documentation site. (#367 via #370)
* Reorganize the layout of the documentation site. (#370)

### Contributors

* @dholth
* @jaimergp
* @jezdez
* @travishathaway made their first contribution in https://github.com/conda/conda-libmamba-solver/pull/370


## 23.11.1 (2023-11-16)

### Enhancements

* Raise a friendlier `InvalidSpec` error instead of `RuntimeError` when libmamba detects a problem in the configured solver jobs. (#352 via #357)
* Ensure specs, `SolverInputState.installed` and `SolverInputState.virtual` containers are consistently sorted. (#378)

### Bug fixes

* Configure pinned specs just once to avoid solver bugs related with their persistence (i.e. inability to downgrade environments if pinned specs are present and a transient dependency needs to be removed). (#354 via #355)
* Detect whether a channel is part of a multichannel so the latter is used in the `PackageRecord` entries for conda-build. Fixes an issue with conda-build and custom multichannels. (#363 via #365)
* Allow authenticated URLs in `default_channels` and other multichannels. (#364 via #366)
* Preserve authentication while reloading local channels. (#366)

### Contributors

* @jaimergp


## 23.11.0 (2023-11-02)

### Bug fixes

* Do not use `libmamba`'s default signal handler so users can `Ctrl-C` from `conda`. (#337 via #340)
* Defer conda-build-specific exception definition and import until it is needed by the solver. (#342)
* Interpret "excluded by strict priority" solver errors as proper satisfiability conflicts and avoid printing related yet uninformative warnings. (#343)
* Ensure that historic specs are kept in the environment, even if that means raising a conflict. (#341 via #345)

### Docs

* Document environment variables used for advanced configuration. (#349)

### Other

* Require `libmambapy >=1.5.3` for improved signal handling and `MatchSpec` syntax compliance. (#347)

### Contributors

* @dholth
* @jaimergp



## 23.9.3 (2023-10-24)

### Bug fixes

* Massage bracket-containing specs (e.g. `ca-certificates[version='>=2023']`) so they are understood by `libmambapy.Query`, fixing a bug where `conda` would erroneously complain about no package records matching the configured pinned specs. (#327 via #328)

### Contributors

* @jaimergp



## 23.9.2 (2023-10-19)

### Bug fixes

* Use the conda version reported at runtime (instead of the one reported by `conda list`) to figure out whether there are conda updates available. (#316)
* Allow the index to be empty in `--offline` runs with no local cache available for the configured channels. (#323)

### Contributors

* @costrouc
* @jaimergp



## 23.9.1 (2023-09-29)

### Enhancements

* Increase performance of `notify_conda_outdated` logic. (#298)

### Bug fixes

* Prevent solver from bouncing between two compatible solutions when the same command is run twice in a row. (#302)

### Contributors

* @costrouc
* @jaimergp



## 23.9.0 (2023-09-28)

### Enhancements

* Expose libmamba's `repoquery` search features as a conda subcommand plugin. (#258)
* Rewrite how we create tasks for `libsolv`, making use of `libmamba`'s `add_pin` features. Requires `libmambapy >=1.5.1`. (#270, #288)
* Name-only pins will lock the corresponding package if installed. ([conda#13031](https://github.com/conda/conda/pull/13031) via #289)
* Use the `.solv` cache for repodata if available and recent. (#295)

### Bug fixes

* Handle commands with no channels passed gracefully. (#256)
* Workaround for missing `noarch` field in returned `PackageRecord` payload. (#257)
* Port logic from [conda/conda#9614](https://github.com/conda/conda/pull/9614), which fixes
  a bug where the `--prune` flag was not working correctly in `conda env update` commands.
  (#270)
* Ensure environments are not aggressively updated to higher priority channels under some conditions. (#240 via #270, #285)
* Do not inject those channels from installed packages that do not exist or are unavailable. (#262 via #274)
* Correctly print all configured channels in `PackagesNotFoundError` exceptions. (#284)
* Do not crash if a `MatchSpec` with a build string is specified in the CLI and there's a pinned spec for the same package name. (#286 via #289)
* Only apply `defaults::pkg` workarounds for the default value `default_channels`. (#292)

### Deprecations

* Users won't be able to override pinned specs with incompatible CLI specs anymore. Instead they must modify their pinned specs explicitly. ([conda#9016](https://github.com/conda/conda/issues/9016) via #289, #294)

### Docs

* Document intentional deviations from conda's `classic` solver behavior. (#289)

### Other

* Explain why `defaults::pkg_name` is broken libmamba 1.5.x ([details](https://github.com/mamba-org/mamba/issues/2431)). (#266)



## 23.7.0 (2023-07-31)

### Enhancements

* Add basic integrations for local channels in conda-build. (#194)

### Bug fixes

* Add backwards-compatible support for the new namespaced settings in `libmamba.Context`. (#192 via #193)
* Fixes an error where a user-supplied package in the CLI would get dropped if the argument happened to match a larger string in the argument list. (#221 via #222)
* Fix authentication in package downloads. (#216 via #226)
* Fix unhandled channels coming from injected virtual packages in `conda-lock`. (#230 via #234)
* Handle URL-encoded channels correctly with recent `libmamba` versions. (#247 via #248)

### Docs

* Added notes about development workflows with libmamba from source. (#191)

### Other

* Adding libmamba/libmambapy as development dependencies within docker images. (#191)

### Contributors

* @costrouc
* @jaimergp
* @conda-bot
* @pre-commit-ci[bot]



## 23.5.0 (2023-05-25)

### Enhancements

* Provide a `CONDA_LIBMAMBA_SOLVER_NO_CHANNELS_FROM_INSTALLED` environment variable to prevent
  channels from being injected from installed packages. This is useful for air-gapped environments
  where outside channels are not available. (#108 via #184)
* Simplify `libmambapy.Context` initialization so we only set the bits that we use. (#209)
* Use the new `RepoInterface` and remove the `SubdirData` subclass workarounds, which requires `conda 23.5.0`.
  (#210)

### Bug fixes

* Fix an issue where running `conda update <package>` would result in the package being _downgraded_ if no newer versions were available. (#71 via #158)
* Ensure unauthenticated channels are not re-injected in the channel lists from installed packages
  if an authenticated equivalent is already present. (#108 via #184)
* Honor `context.repodata_threads`. (#200)
* Do not set `quiet` manually when `context.json` is true. (#187)

### Deprecations

* Remove unneeded user-agent tests. (#183)

### Docs

* Document known solver behavior differences. (#115, #131 via #197)
* Update development docs to reflect changes in build system and other inaccuracies. (#208)

### Other

* Add tests reproducing the known solver differences. (#115, #131 via #197)
* Skip tests on libmamba 1.4.2 temporarily to workaround some test failures. Tracked by #186. (#187)

### Contributors

* @jakirkham made their first contribution in https://github.com/conda/conda-libmamba-solver/pull/189
* @costrouc
* @jaimergp
* @jezdez
* @kenodegard
* @conda-bot
* @pre-commit-ci[bot]



## 23.3.0 (2023-03-31)

### Enhancements

* Simplify exception parsing and enable new (experimental) conflict reports in `libmamba`. (#102 via #103, #160)
* Use `conda`'s `SubdirData` for all repodata fetching and caching. (#59, #68 via #65, #171)

### Bug fixes

* Disable lockfiles within libmambapy to conform with conda's behavior of not using them. (#120)
* Fix JSON serialization errors in some exceptions. (#140 via #142)
* Fix API breakage upstream: `SubdirData.cache_path_json` property changed from `str` to `PrefixPath`. Depend directly on `boltons.setutils.IndexedSet`. (#151)
* Updated bundled conda recipe and corresponding CI workflow. (#166)
* Bumped minimum conda version from 22.11.1 -> 23.3.0 due to change in boltons IndexedSet. (#170)
* Add workaround for `defaults::<pkg_name>` specs. (#173 via #172)

### Deprecations

* Python 3.7 is no longer supported. The minimum version is now 3.8. (#174)

### Other

* Change the build-system to `hatchling` + `hatch-cvs` for a `setuptools-scm`-like versioning setup. (#128 via #127)
* Add conda-forge based CI environments. (#133)
* Fix cache directory in flaky test. (#157)
* CI: Pin `minio` to `2023-03-13T19-46-17Z` to avoid breaking changes. (#159)
* Require `libmamba 1.4.1` or greater and remove unused code paths. (#165)

### Contributors

* @AlbertDeFusco made their first contribution in https://github.com/conda/conda-libmamba-solver/pull/142
* @costrouc
* @jaimergp
* @jezdez
* @conda-bot
* @pre-commit-ci[bot]



## [23.1.0] - 2023-01-31

### Bug fixes

* Fix "Packages Not Found" error messages to be more accurate and informative. (#96 via #101)
* Ensure solves are deterministic and input order independent. (#75 via #111)
* Fix compatibility errors with newer conda versions >=23.1.0 since we are using an internal API SubdirData. (#118 via #119)

### Docs

* Mention expected versions and how to upgrade from experimental builds. (#89 via #93)

### Other

* CI: Add scheduled runs with self-reported issues. (#60 via #106)
* Fix typo in workflow documentation so it is consistent with the setup page. (#110)

### Contributors

* @costrouc made their first contribution in #110
* @jaimergp
* @jezdez
* @conda-bot
* @pre-commit-ci[bot]


## [22.12.0] - 2022-12-01

### Upgrade notice
To upgrade to `conda-libmamba-solver 22.12.0` please update to `conda 22.11.0` using the "classic" solver first:

```
$ CONDA_EXPERIMENTAL_SOLVER=classic conda install -n base conda=22.11.0
```

and then install a new version of conda-libmamba-solver:

```
$ CONDA_EXPERIMENTAL_SOLVER=classic conda install -n base conda-libmamba-solver=22.12.0
```

Afterwards, please use the new `CONDA_SOLVER` environment variable and ``--solver`` as mentioned below.

### Added

* Added a new documentation site: https://conda.github.io/conda-libmamba-solver/ (#58)
* Added [CEP 4](https://github.com/conda-incubator/ceps/blob/main/cep-4.md) compatible plugin for conda's `solvers` plugin hook. (#63)

### Changed

* The `conda-libmamba-solver` package is now generally available, removes the `experimental` label. (#53)
* The index will also load channels only listed as part the installed packages in the active prefix. (#52)
* Updated compatibility to [mamba 1.0.0](https://github.com/mamba-org/mamba/releases/tag/2022.11.01) and [conda 22.11.0](https://github.com/conda/conda/releases/tag/22.11.0). (#78)

### Deprecated

* Deprecate support for Python 3.6.x.

### Fixed

* Fixed a wrong dependency on libmambapy. (#90)

* If missing or empty, package records will have their `subdir` field populated by the channel platform. (#53)

## [22.8.1] - 2022-08-25

### Fixed

* Amend packaging metadata (#51)

## [22.8.0] - 2022-08-24

### Added

* Check if conda is outdated with `libmamba` instead of relying on conda's implementation (#46)

### Changed

* Rely on conda's `SubdirData` as a fallback for channel protocols not supported by `libmamba` (#49)

### Deprecated

* Deprecate `libmamba-draft` solver variant (#45)

### Removed

* Remove legacy debugging code and file-logging based on stream capture (#48)

## [22.6.0] - 2022-06-28

### Added

* Custom user agent (#29)
* Compatibility with conda-build (#30)

### Changed

* Enable support for user-defined `repodata_fn` while ignoring `current_repodata.json` (#34)
* Faster Python version changes (#33)
* Remove base environment protection (#43)

### Fixed

* Fix libmamba 0.23 compatibility (#35)
* Fix handling of `*`-enabled build strings (#36)
* Fix `escape_channel_url` problems (#32)
* Fix error reporting if S3-backed channels are used (#41)

## [22.3.1] - 2022-03-23

### Fixed

* Make sure `noarch` packages get reinstalled if Python version changed (#26)
* Accept star-only version specs (e.g. `libblas=*=*mkl`) and fix support for `channel::package` syntax (#25)
* Enable support for authenticated channels (#23)

## [22.3.0] - 2022-03-09

_First public release_

## [22.2.0] - 2022-02-01

_Internal pre-release as a separate repository._

<!-- Hyperlinks --->

[Unreleased]: https://github.com/conda/conda-libmamba-solver/compare/22.8.1..main
[22.3.1]: https://github.com/conda/conda-libmamba-solver/releases/tag/22.3.1
[22.3.0]: https://github.com/conda/conda-libmamba-solver/releases/tag/22.3.0
[22.2.0]: https://github.com/conda/conda-libmamba-solver/releases/tag/22.2.0
[22.6.0]: https://github.com/conda/conda-libmamba-solver/releases/tag/22.6.0
[22.8.0]: https://github.com/conda/conda-libmamba-solver/releases/tag/22.8.0
[22.8.1]: https://github.com/conda/conda-libmamba-solver/releases/tag/22.8.1
[22.12.0]: https://github.com/conda/conda-libmamba-solver/releases/tag/22.12.0
[23.1.0]: https://github.com/conda/conda-libmamba-solver/releases/tag/23.1.0
