# Copyright (C) 2022 Anaconda, Inc
# Copyright (C) 2023 conda
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2024 conda
# SPDX-License-Identifier: BSD-3-Clause
"""
This module defines the conda.core.solve.Solver interface and its immediate helpers
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from collections import defaultdict
from contextlib import nullcontext
from functools import cache
from inspect import stack
from itertools import chain
from textwrap import dedent
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from conda import __version__ as _conda_version
from conda.base.constants import (
    REPODATA_FN,
    UNKNOWN_CHANNEL,
    ChannelPriority,
)
from conda.base.context import context
from conda.common.constants import NULL
from conda.common.io import time_recorder
from conda.common.path import paths_equal
from conda.common.url import percent_decode
from conda.core.prefix_data import PrefixData
from conda.core.solve import Solver
from conda.exceptions import (
    CondaValueError,
    PackagesNotFoundError,
    UnsatisfiableError,
)
from conda.models.channel import Channel
from conda.models.match_spec import MatchSpec
from conda.models.records import PackageRecord
from conda.models.version import VersionOrder
from conda.reporters import get_spinner
from libmambapy.solver import Request, Solution
from libmambapy.solver.libsolv import Solver as LibsolvSolver
from libmambapy.specs import MatchSpec as LibmambaMatchSpec
from libmambapy.specs import NoArchType

from . import __version__
from .exceptions import LibMambaUnsatisfiableError
from .index import LibMambaIndexHelper
from .mamba_utils import (
    init_libmamba_context,
    mamba_version,
    problems_format_auto,
    problems_format_nocolor,
)
from .state import SolverInputState, SolverOutputState

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from contextlib import AbstractContextManager

    from boltons.setutils import IndexedSet
    from conda.auxlib import _Null
    from conda.base.constants import (
        DepsModifier,
        UpdateModifier,
    )
    from conda.common.path import PathType
    from conda.gateways.shards import BuildRepodataSubset
    from libmambapy.solver.libsolv import Database, UnSolvable
    from libmambapy.specs import PackageInfo

log = logging.getLogger(f"conda.{__name__}")

# Same order as the alternatives of libmamba's ``Request::Job`` variant, which libmamba's
# ``order_request`` sorts by first. We sort the jobs ourselves (see
# ``LibMambaSolver._sort_request_jobs``) and keep that order.
_JOB_TYPE_ORDER = (
    Request.Install,
    Request.Remove,
    Request.Update,
    Request.UpdateAll,
    Request.Keep,
    Request.Freeze,
    Request.Pin,
)


class LibMambaSolver(Solver):
    MAX_SOLVER_ATTEMPTS_CAP = 10
    _uses_ssc = False
    # Set on the solve that `--update-deps` runs inside the outer solve, which
    # already shows the progress and the outdated conda notice.
    _nested = False

    @staticmethod
    @cache
    def user_agent() -> str:
        """
        Expose this identifier to allow conda to extend its user agent if required
        """
        return f"conda-libmamba-solver/{__version__} libmambapy/{mamba_version()}"

    def __init__(
        self,
        prefix: PathType,
        channels: Iterable[Channel | str],
        subdirs: Iterable[str] = (),
        specs_to_add: Iterable[MatchSpec | str] = (),
        specs_to_remove: Iterable[MatchSpec | str] = (),
        repodata_fn: str = REPODATA_FN,
        command: str | _Null = NULL,
        *,
        build_repodata_subset: BuildRepodataSubset | None = None,
    ):
        if specs_to_add and specs_to_remove:
            raise ValueError(
                "Only one of `specs_to_add` and `specs_to_remove` can be set at a time"
            )
        if specs_to_remove and command is NULL:
            command = "remove"

        super().__init__(
            os.fspath(prefix),
            channels,
            subdirs=subdirs,
            specs_to_add=specs_to_add,
            specs_to_remove=specs_to_remove,
            repodata_fn=repodata_fn,
            command=command,
        )
        if self.subdirs is NULL or not self.subdirs:
            self.subdirs = context.subdirs
        if "noarch" not in self.subdirs:
            # Problem: Conda build generates a custom index which happens to "forget" about
            # noarch on purpose when creating the build/host environments, since it merges
            # both as if they were all in the native subdir. This causes package-not-found
            # errors because we are not using the patched index.
            # Fix: just add noarch to subdirs because it should always be there anyway.
            self.subdirs = (*self.subdirs, "noarch")

        self._repodata_fn = self._maybe_ignore_current_repodata()
        self._build_repodata_subset = build_repodata_subset
        self._libmamba_context = init_libmamba_context(
            channels=tuple(c.canonical_name for c in self.channels),
            platform=next(s for s in self.subdirs if s != "noarch"),
            target_prefix=str(self.prefix),
        )

    def solve_final_state(
        self,
        update_modifier: UpdateModifier | _Null = NULL,
        deps_modifier: DepsModifier | _Null = NULL,
        prune: bool | _Null = NULL,
        ignore_pinned: bool | _Null = NULL,
        force_remove: bool | _Null = NULL,
        should_retry_solve: bool = False,
    ) -> IndexedSet[PackageRecord]:
        if not self._nested:
            self._log_info()
        in_state = SolverInputState(
            prefix=self.prefix,
            requested=self.specs_to_add or self.specs_to_remove,
            update_modifier=update_modifier,
            deps_modifier=deps_modifier,
            prune=prune,
            ignore_pinned=ignore_pinned,
            force_remove=force_remove,
            command=self._command,
        )
        out_state = SolverOutputState(solver_input_state=in_state)

        # These tasks do _not_ require a solver...
        maybe_final_state = out_state.early_exit()
        if maybe_final_state is not None:
            return maybe_final_state

        channels = self._collect_channel_list(in_state)
        conda_build_channels = self._collect_channels_subdirs_from_conda_build(seen=set(channels))
        with self._spinner(
            self._collect_all_metadata_spinner_message(channels, conda_build_channels),
        ):
            # only called here by c-l-s
            index = self._collect_all_metadata(
                channels=channels,
                conda_build_channels=conda_build_channels,
                subdirs=self.subdirs,
                in_state=in_state,
            )
            out_state.check_for_pin_conflicts(index)

        with self._spinner(
            self._solving_loop_spinner_message(),
        ):
            # This function will copy and mutate `out_state`
            # Make sure we get the latest copy to return the correct solution below
            out_state = self._solving_loop(in_state, out_state, index)
            self.neutered_specs = tuple(out_state.neutered.values())
            solution = out_state.current_solution

        # Check whether conda can be updated; this is normally done in .solve_for_diff()
        # but we are doing it now so we can reuse the index
        if not self._nested:
            self._notify_conda_outdated(None, index, solution)

        return solution

    def _spinner(self, message: str) -> AbstractContextManager:
        return nullcontext() if self._nested else get_spinner(message)

    # region Metadata collection
    ############################

    def _collect_all_metadata_spinner_message(
        self,
        channels: Iterable[Channel],
        conda_build_channels: Iterable[Channel | str] = (),
    ) -> str:
        if self._called_from_conda_build():
            msg = "Reloading output folder"
            if conda_build_channels:
                names = list(
                    dict.fromkeys([Channel(c).canonical_name for c in conda_build_channels])
                )
                msg += f" ({', '.join(names)})"
            return msg

        canonical_names = list(dict.fromkeys([c.canonical_name for c in channels]))
        canonical_names_dashed = "\n - ".join(canonical_names)
        return (
            f"Channels:\n"
            f" - {canonical_names_dashed}\n"
            f"Platform: {next((s for s in self.subdirs if s != 'noarch'), context.subdir)}\n"
            f"Collecting package metadata ({self._repodata_fn})"
        )

    def _collect_channel_list(self, in_state: SolverInputState) -> list[Channel]:
        # Aggregate channels and subdirs
        deduped_channels = {}
        for channel in chain(
            self.channels, in_state.channels_from_specs(), in_state.maybe_free_channel()
        ):
            if channel_platform := getattr(channel, "platform", None):
                if channel_platform not in self.subdirs:
                    log.info(
                        "Channel %s defines platform %s which is not part of subdirs=%s. "
                        "Ignoring platform attribute...",
                        channel,
                        channel_platform,
                        self.subdirs,
                    )
                # Remove 'Channel.platform' to avoid missing subdirs. Channel.urls() will ignore
                # our explicitly passed subdirs if .platform is defined!
                channel = Channel(**{k: v for k, v in channel.dump().items() if k != "platform"})
            deduped_channels[channel] = None
        return list(deduped_channels)

    def _collect_channels_subdirs_from_conda_build(
        self,
        seen: set[Channel] | None = None,
    ) -> list[Channel]:
        if self._called_from_conda_build():
            seen = seen or set()
            # We need to recover the local dirs (conda-build's local, output_folder, etc)
            # from the index. This is a bit of a hack, but it works.
            conda_build_channels = {}
            index = self._index
            expanded_channels = getattr(index, "expanded_channels", None)
            if expanded_channels is not None:
                # Lazy conda Index (conda >= 24.9): the Channel objects are
                # available without realizing the index. Iterating the index
                # itself (``for record in index``) would call ``Index.data``
                # and eagerly construct a PackageRecord for every package of
                # every channel, only to find the handful of ``file://``
                # channels conda-build registered. That cost is measured in
                # minutes for conda-forge-sized channels. See
                # conda/conda-build#4961.
                channels = expanded_channels
            else:
                # Plain dict of records (older conda-build or custom index).
                channels = (record.channel for record in index or {})
            for channel in channels:
                if channel.scheme == "file":
                    # Remove 'Channel.platform' to avoid missing subdirs. Channel.urls()
                    # will ignore our explicitly passed subdirs if .platform is defined!
                    channel = Channel(
                        **{k: v for k, v in channel.dump().items() if k != "platform"}
                    )
                    if channel not in seen:
                        conda_build_channels.setdefault(channel)
            return list(conda_build_channels)
        return []

    @time_recorder(module_name=__name__)
    def _collect_all_metadata(
        self,
        channels: Iterable[Channel],
        conda_build_channels: Iterable[Channel],
        subdirs: Iterable[str],
        in_state: SolverInputState | None,
    ) -> LibMambaIndexHelper:
        index = LibMambaIndexHelper(
            channels=[*conda_build_channels, *channels],
            subdirs=subdirs,
            repodata_fn=self._repodata_fn,
            installed_records=(
                *in_state.installed.values(),
                *in_state.virtual.values(),
            ),
            pkgs_dirs=context.pkgs_dirs if context.offline else (),
            in_state=in_state,
            build_repodata_subset=self._build_repodata_subset,
        )
        for channel in conda_build_channels:
            index.reload_channel(channel)
        return index

    # endregion

    # region Solving
    ################

    def _solving_loop_spinner_message(self) -> str:
        """This shouldn't be our responsibility, but the CLI / app's..."""
        prefix_name = os.path.basename(self.prefix)
        if self._called_from_conda_build():
            if "_env" in prefix_name:
                env_name = "_".join(prefix_name.split("_")[:3])
                return f"Solving environment ({env_name})"
            else:
                # https://github.com/conda/conda-build/blob/e0884b626a/conda_build/environ.py#L1035-L1036
                return "Getting pinned dependencies"
        return "Solving environment"

    @time_recorder(module_name=__name__)
    def _solving_loop(
        self,
        in_state: SolverInputState,
        out_state: SolverOutputState,
        index: LibMambaIndexHelper,
    ) -> IndexedSet[PackageRecord]:
        outcome = None
        for attempt in range(1, self._max_attempts(in_state) + 1):
            try:
                solved, outcome = self._solve_attempt(in_state, out_state, index, attempt=attempt)
                if solved:
                    break
            except (UnsatisfiableError, PackagesNotFoundError):
                solved = False
                break  # try with last attempt
            else:  # didn't solve yet, but can retry
                out_state = SolverOutputState(
                    solver_input_state=in_state,
                    records=dict(out_state.records),
                    for_history=dict(out_state.for_history),
                    neutered=dict(out_state.neutered),
                    conflicts=dict(out_state.conflicts),
                    pins=dict(out_state.pins),
                )
        if not solved:
            # Conflicts only relax installed and history specs, so without either the
            # last attempt would send the same request and fail the same way again
            if in_state.installed or in_state.history or outcome is None:
                log.debug("Last attempt: reporting all installed as conflicts")
                out_state.conflicts.update(
                    {
                        name: record.to_match_spec()
                        for name, record in in_state.installed.items()
                        if not record.is_unmanageable
                    }
                )
                solved, outcome = self._solve_attempt(
                    in_state, out_state, index, attempt=attempt + 1
                )
            if not solved:
                message = self._prepare_problems_message(outcome, index.db, out_state)
                exc = LibMambaUnsatisfiableError(message)
                exc.allow_retry = False
                raise exc

        # We didn't fail? Nice, let's return the calculated state
        self._export_solution(index, out_state, outcome)

        # Run post-solve tasks
        out_state.post_solve(solver=self)

        return out_state

    def _solve_attempt(
        self,
        in_state: SolverInputState,
        out_state: SolverOutputState,
        index: LibMambaIndexHelper,
        attempt: int = 1,
    ) -> tuple[bool, Solution | UnSolvable]:
        log.info("Solver attempt: #%d", attempt)
        log.debug("Current conflicts (including learnt ones): %r", out_state.conflicts)
        flags = self._solver_flags(in_state)
        jobs = self._specs_to_request_jobs(in_state, out_state, index)
        request = Request(jobs=jobs, flags=flags)
        solver = LibsolvSolver()
        outcome = solver.solve(index.db, request)
        if (
            isinstance(outcome, Solution)
            and not in_state.is_removing
            and not in_state.prune
            and "python" in in_state.installed
            and "python" in in_state.history
            and "python" not in in_state.requested
            and "python" not in in_state.pinned
            and "python" not in in_state.always_update
            and any(
                getattr(getattr(action, "remove", None), "name", None) == "python"
                for action in outcome.actions
            )
            and not any(
                getattr(getattr(action, "install", None), "name", None) == "python"
                for action in outcome.actions
            )
            and not self._called_from_conda_build()
        ):
            # A history pin constrains Python but allows it to be absent. Require its
            # presence only if needed, so an Install job does not hold back updates.
            jobs.append(Request.Install(self._conda_spec_to_libmamba_spec(MatchSpec("python"))))
            outcome = solver.solve(index.db, Request(jobs=jobs, flags=flags))
        if isinstance(outcome, Solution):
            out_state.conflicts.clear()
            return True, outcome
        old_conflicts = out_state.conflicts.copy()
        new_conflicts = self._maybe_raise_for_problems(outcome, index, out_state, old_conflicts)
        if log.isEnabledFor(logging.DEBUG):
            problems_as_str = outcome.problems_to_str(index.db)
            log.debug(
                "Attempt %d failed with %s conflicts:\n%s",
                attempt,
                len(new_conflicts),
                problems_as_str,
            )
        out_state.conflicts.update(new_conflicts)
        return False, outcome

    def _solver_flags(self, in_state: SolverInputState) -> Request.Flags:
        flags = {
            "allow_downgrade": not in_state.is_updating,
            # About flags.allow_uninstall = True:
            # We used to set this to False on a global basis and then add jobs
            # individually with ALLOW_UNINSTALL=True. Libmamba v2 has a Keep job instead now.
            "allow_uninstall": True,
            "force_reinstall": in_state.force_reinstall,
            "keep_dependencies": True,
            "keep_user_specs": True,
            # Jobs are sorted in _sort_request_jobs; libmamba must not re-sort them
            "order_request": False,
            "strict_repo_priority": context.channel_priority is ChannelPriority.STRICT,
        }
        if log.isEnabledFor(logging.DEBUG):
            log.debug("Using solver flags:\n%s", json.dumps(flags, indent=2))
        return Request.Flags(**flags)

    def _specs_to_request_jobs(
        self,
        in_state: SolverInputState,
        out_state: SolverOutputState,
        index: LibMambaIndexHelper | None = None,
    ) -> list[Request.Job]:
        if in_state.is_removing:
            jobs = self._specs_to_request_jobs_remove(in_state, out_state)
        elif self._called_from_conda_build():
            jobs = self._specs_to_request_jobs_conda_build(in_state, out_state)
        else:
            jobs = self._specs_to_request_jobs_add(in_state, out_state)

        python_first = index is not None and self._python_variant_in_question(jobs, index)
        request_jobs = []
        json_friendly = {}
        for JobType, specs in self._sort_request_jobs(jobs, python_first).items():
            for idx, conda_spec in enumerate(specs, 1):
                libmamba_spec = self._conda_spec_to_libmamba_spec(conda_spec)
                request_jobs.append(JobType(libmamba_spec))
                if log.isEnabledFor(logging.INFO):
                    json_friendly.setdefault(JobType.__name__, []).append(str(conda_spec))
                if JobType == Request.Pin:
                    conda_spec = MatchSpec(conda_spec)
                    out_state.pins[f"pin-{idx}"] = conda_spec
        if log.isEnabledFor(logging.INFO):
            json_str = json.dumps(json_friendly, indent=2)
            log.info("The solver will handle these requests:\n%s", json_str)
        return request_jobs

    @staticmethod
    def _is_versioned_python(spec: MatchSpec | str) -> bool:
        spec = MatchSpec(spec)
        return spec.name == "python" and not spec.is_name_only_spec

    @staticmethod
    def _is_free_threading(track_features: Iterable[str]) -> bool:
        # conda-forge: "py_freethreading"; defaults: "free-threading"
        return any(
            "freethreading" in feature.replace("-", "").replace("_", "").lower()
            for feature in track_features
        )

    def _python_variant_in_question(
        self,
        jobs: Mapping[type, Sequence[MatchSpec | str]],
        index: LibMambaIndexHelper,
    ) -> bool:
        """
        Whether an explicit ``python`` spec in an Install or Update job matches both
        free-threading and regular (GIL) python builds, leaving libsolv that choice.

        Only then does python's own job need to be decided before its dependents; see
        ``_sort_request_jobs``. Other python variants with track_features (e.g. ``pypy`` on
        older conda-forge, which ``python=3.8`` still matches) don't trigger it: deciding python
        first there costs more than it fixes (``test_old_panel``).
        """
        for job_type in (Request.Install, Request.Update):
            for spec in jobs.get(job_type, ()):
                if not self._is_versioned_python(spec):
                    continue
                candidates = index.db.packages_matching(self._conda_spec_to_libmamba_spec(spec))
                kinds = {self._is_free_threading(pkg.track_features) for pkg in candidates}
                if kinds == {True, False}:
                    log.debug("Deciding %s first: it matches GIL and free-threading builds", spec)
                    return True
        return False

    @classmethod
    def _sort_request_jobs(
        cls,
        jobs: Mapping[type, Sequence[MatchSpec | str]],
        python_first: bool = False,
    ) -> dict[type, list[MatchSpec | str]]:
        """
        Order the jobs the way libsolv will decide them.

        libsolv decides the job rules in order, and each decision prunes the candidates of later
        jobs. Job types follow the order of libmamba's ``Request::Job`` variant, and specs of the
        same type are sorted by name. This is what libmamba's ``order_request`` does.

        If ``python_first`` is set, a ``python`` spec with a version or build constraint goes
        first. Then python's own track_features penalty (e.g. for free-threading builds) applies
        to python itself; if a dependent package is decided first, the build it picks can drag
        along a python variant the user did not ask for (conda-libmamba-solver#1042).

        Whichever job is decided first gets its best candidate, and later jobs adapt. Deciding
        python first in general makes python's newest build win over the newest versions of
        the other packages (``test_old_panel`` gets an ancient panel with ``python=3.8 lumen``),
        so callers enable it only when python's builds include both free-threading and GIL
        variants; see ``_python_variant_in_question``.
        """

        def key(spec: MatchSpec | str) -> tuple[bool, str]:
            first = python_first and cls._is_versioned_python(spec)
            return (not first, MatchSpec(spec).name)

        return {
            job_type: sorted(jobs[job_type], key=key)
            for job_type in _JOB_TYPE_ORDER
            if jobs.get(job_type)
        }

    def _lock_virtual_packages(self, tasks: dict, in_state: SolverInputState) -> None:
        """Pin the host's virtual packages present for a prefix solve.

        Virtual packages (e.g. ``__cuda``) model immutable host state. The
        solver runs with ``allow_uninstall=True``, so unless they are forced
        to be present, libsolv may drop a virtual package from the installed repo to
        dodge a ``constrains`` rule that references it (silently ignoring
        ``__cuda>=13`` on a host providing ``__cuda==12`` for example).
        Keeping them at their current version keeps them present so such
        constraints are enforced.
        """
        tasktype = Request.Keep if in_state.is_removing else Request.Install
        for record in in_state.virtual.values():
            tasks[tasktype].append(record.to_match_spec().conda_build_form())

    def _specs_to_request_jobs_add(
        self,
        in_state: SolverInputState,
        out_state: SolverOutputState,
    ) -> dict[Request, list[MatchSpec | str]]:
        tasks = defaultdict(list)

        # Protect history and aggressive updates from being uninstalled if possible. From libsolv
        # docs: "The matching installed packages are considered to be installed by a user, thus not
        # installed to fulfill some dependency. This is needed input for the calculation of
        # unneeded packages for jobs that have the SOLVER_CLEANDEPS flag set."
        user_installed = {
            pkg
            for pkg in (
                *in_state.history,
                *in_state.aggressive_updates,
                *in_state.pinned,
                *in_state.do_not_remove,
            )
            if pkg in in_state.installed
        }

        # Fast-track python version changes (Part 1/2)
        # ## When the Python version changes, this implies all packages depending on
        # ## python will be reinstalled too. This can mean that we'll have to try for every
        # ## installed package to result in a conflict before we get to actually solve everything
        # ## A workaround is to let all non-noarch python-depending specs to "float" by marking
        # ## them as a conflict preemptively
        python_version_might_change = False
        installed_python = in_state.installed.get("python")
        to_be_installed_python = out_state.specs.get("python")
        if installed_python and to_be_installed_python:
            python_version_might_change = not to_be_installed_python.match(installed_python)

        for name in out_state.specs:
            installed: PackageRecord = in_state.installed.get(name)
            if installed:
                installed_spec = self._check_spec_compat(installed.to_match_spec())
            else:
                installed_spec = None
            requested: MatchSpec = self._check_spec_compat(in_state.requested.get(name))
            history: MatchSpec = self._check_spec_compat(in_state.history.get(name))
            pinned: MatchSpec = self._check_spec_compat(in_state.pinned.get(name))
            conflicting: MatchSpec = self._check_spec_compat(out_state.conflicts.get(name))

            if name in user_installed and not in_state.prune and not conflicting:
                tasks[Request.Keep].append(installed_spec)

            # These specs are explicit in some sort of way
            if pinned and not pinned.is_name_only_spec:
                # these are the EXPLICIT pins; conda also uses implicit pinning to
                # constrain updates too but those can be overridden in case of conflicts.
                # name-only pins are treated as locks when installed, see below
                tasks[Request.Pin].append(pinned)
            elif name == "python" and installed and not pinned and not requested:
                # Classic major.minor business rule: do not float python beyond X.Y.*
                # unless the user requested python explicitly. Pin is compatible with
                # Update (below), so --update-all can still take patch releases.
                pyver = ".".join(installed.version.split(".")[:2])
                tasks[Request.Pin].append(f"python {pyver}.*")
            # in libmamba, pins and installs are compatible tasks (pin only constrains,
            # does not 'request' a package). In classic, pins were actually targeted installs
            # so they were exclusive
            if requested:
                if requested.is_name_only_spec and pinned and not pinned.is_name_only_spec:
                    # for name-only specs, this is a no-op; we already added the pin above
                    # but we will constrain it again in the install task to have better
                    # error messages if not solvable
                    spec = pinned
                else:
                    spec = requested
                if installed:
                    tasks[Request.Update].append(spec)
                    if name not in (MatchSpec(spec).name for spec in tasks[Request.Keep]):
                        tasks[Request.Keep].append(name)
                else:
                    tasks[Request.Install].append(spec)
            elif name in in_state.always_update:
                tasks[Request.Update].append(name)
            # These specs are "implicit"; the solver logic massages them for better UX
            # as long as they don't cause trouble
            elif in_state.prune:
                continue
            elif history:
                # Constrain Python without preferring the installed version over the
                # newest requested packages. Preserve history relaxation below.
                task_type = (
                    Request.Pin
                    if name == "python" and installed and not pinned
                    else Request.Install
                )
                if conflicting and history.strictness == 3:
                    # relax name-version-build (strictness=3) history specs that cause conflicts
                    # this is called neutering and makes test_neutering_of_historic_specs pass
                    version = str(history.version or "")
                    if version.startswith("=="):
                        spec_str = f"{name} {version[2:]}"
                    elif version.startswith(("!=", ">", "<")):
                        spec_str = f"{name} {version}"
                    elif version:
                        spec_str = f"{name} {version}.*"
                    else:
                        spec_str = name
                    tasks[task_type].append(spec_str)
                else:
                    tasks[task_type].append(history)
            elif installed:
                if conflicting:
                    # NOTE: We don't do anything now with conflicting installed.
                    # We rely on Flags.allow_uninstall = True doing the right thing.
                    # We are protecting important things with Keep or Freeze instead.
                    pass
                else:
                    # we freeze everything else as installed
                    lock = in_state.update_modifier.FREEZE_INSTALLED
                    if pinned and pinned.is_name_only_spec:
                        # name-only pins are treated as locks when installed
                        lock = True
                    if python_version_might_change and installed.noarch is None:
                        for dep in installed.depends:
                            if MatchSpec(dep).name in ("python", "python_abi"):
                                lock = False
                                break
                    if lock:
                        tasks[Request.Freeze].append(installed_spec)
                    # enabling this else branch makes
                    # conda/conda's tests/core/test_solve.py::test_freeze_deps_1[libmamba] fail
                    # else:
                    #     tasks[Request.Keep].append(name)

        self._lock_virtual_packages(tasks, in_state)

        # Sort tasks by priority
        # This ensures that more important tasks are added to the solver first
        returned_tasks = {}
        for task_type in (
            Request.Pin,
            Request.Install,
            Request.Update,
            Request.Keep,
            Request.Freeze,
        ):
            if task_type in tasks:
                returned_tasks[task_type] = tasks[task_type]
        return returned_tasks

    def _specs_to_request_jobs_remove(
        self, in_state: SolverInputState, out_state: SolverOutputState
    ) -> dict[Request, list[MatchSpec | str]]:
        # TODO: Consider merging add/remove in a single logic this so there's no split

        tasks = defaultdict(list)

        # Protect history and aggressive updates from being uninstalled if possible
        for name, record in out_state.records.items():
            if name in in_state.history or name in in_state.aggressive_updates:
                # MatchSpecs constructed from PackageRecords get parsed too
                # strictly if exported via str(). Use .conda_build_form() directly.
                spec = record.to_match_spec().conda_build_form()
                tasks[Request.Keep].append(spec)

        # No complications here: delete requested and their deps
        # TODO: There are some flags to take care of here, namely:
        # --all
        # --no-deps
        # --deps-only
        for name, spec in in_state.requested.items():
            spec = self._check_spec_compat(spec)
            tasks[Request.Remove].append(str(spec))

        self._lock_virtual_packages(tasks, in_state)

        return dict(tasks)

    def _specs_to_request_jobs_conda_build(
        self, in_state: SolverInputState, out_state: SolverOutputState
    ) -> dict[Request, list[MatchSpec | str]]:
        tasks = defaultdict(list)
        for name, spec in in_state.requested.items():
            if name.startswith("__"):
                continue
            spec = self._check_spec_compat(spec)
            spec = self._fix_version_field_for_conda_build(spec)
            tasks[Request.Install].append(spec.conda_build_form())

        self._lock_virtual_packages(tasks, in_state)
        return dict(tasks)

    # endregion

    # region Export to conda
    ########################

    def _export_solution(
        self,
        index: LibMambaIndexHelper,
        out_state: SolverOutputState,
        solution: Solution,
    ) -> SolverOutputState:
        for action in solution.actions:
            record_to_install: PackageInfo = getattr(action, "install", None)
            record_to_remove: PackageInfo = getattr(action, "remove", None)
            if record_to_install:
                if record_to_install.name.startswith("__"):
                    continue
                record = self._package_info_to_package_record(record_to_install, index)
                out_state.records[record.name] = record
            elif record_to_remove:
                if record_to_remove.name.startswith("__"):
                    continue
                record = self._package_info_to_package_record(record_to_remove, index)
                out_state.records.pop(record.name, None)
        return out_state

    def _package_info_to_package_record(
        self,
        pkg: PackageInfo,
        index: LibMambaIndexHelper,
    ) -> PackageRecord:
        if pkg.noarch == NoArchType.Python:
            noarch = "python"
        elif pkg.noarch == NoArchType.Generic:
            noarch = "generic"
        else:
            noarch = None
        # The package download logic needs the URL with credentials
        for repo_info in index.repos:
            if pkg.package_url.startswith(repo_info.url_no_cred):
                url = pkg.package_url.replace(repo_info.url_no_cred, repo_info.url_w_cred)
                break
        else:
            url = pkg.package_url
        url_parts = urlsplit(url)
        url = url_parts._replace(path=percent_decode(url_parts.path)).geturl()

        # Signature verification requires channel information _with_ subdir data
        channel = Channel(pkg.channel)
        if not channel.subdir:
            # conda caches channels created using single values
            # Avoid the cache by using keyword arguments
            channel = Channel(
                scheme=channel.scheme,
                auth=channel.auth,
                location=channel.location,
                token=channel.token,
                name=channel.name,
                platform=pkg.platform,
                package_filename=channel.package_filename,
            )

        return PackageRecord(
            name=pkg.name,
            version=pkg.version,
            build=pkg.build_string,  # NOTE: Different attribute name
            build_number=pkg.build_number,
            channel=channel,
            url=url,
            subdir=pkg.platform,  # NOTE: Different attribute name
            fn=pkg.filename,  # NOTE: Different attribute name
            license=pkg.license,
            python_site_packages_path=getattr(pkg, "python_site_packages_path", "") or None,
            # libmamba reports a missing checksum as ""
            md5=pkg.md5 or None,
            sha256=pkg.sha256 or None,
            track_features=pkg.track_features,
            depends=pkg.dependencies,  # NOTE: Different attribute name
            constrains=pkg.constrains,
            defaulted_keys=pkg.defaulted_keys,
            noarch=noarch,
            size=pkg.size,
            timestamp=pkg.timestamp,
        )

    # endregion

    # region Error reporting
    ########################

    @classmethod
    def _parse_problems(cls, unsolvable: UnSolvable, db: Database) -> Mapping[str, MatchSpec]:
        """
        Problems can signal either unsatisfiability or unavailability.
        First will raise LibmambaUnsatisfiableError.
        Second will raise PackagesNotFoundError.

        Libmamba can return spec strings in two formats:
        - With dashes, e.g. package-1.2.3-h5487548_0
        - à la conda-build, e.g. package 1.2.* *
        - just names, e.g. package
        """
        conflicts = []
        not_found = []
        problems = []
        has_unsupported = False
        for problem in unsolvable.problems(db):
            if problem == "unsupported request":
                has_unsupported = True
            else:
                problems.append(problem)
        if has_unsupported:  # we put it at the end to prioritize other more meaningful problems
            problems.append("unsupported request")

        try:
            explained_problems = unsolvable.explain_problems(db, problems_format_nocolor)
        except Exception as exc:
            log.debug("Cannot explain problems", exc_info=exc)
            explained_problems = ""
        for line in problems:
            words = line.split()
            if "none of the providers can be installed" in line:
                if words[0] != "package" or words[2] != "requires":
                    raise ValueError(f"Unknown message: {line}")
                conflicts.append(cls._matchspec_from_error_str(words[1]))
                end = words.index("but")
                conflicts.append(cls._matchspec_from_error_str(words[3:end]))
            elif "nothing provides" in line:
                start, marker = None, None
                for i, word in enumerate(words):
                    if word == "needed":
                        marker = i
                    elif word == "provides":
                        start = i + 1
                if marker is not None:
                    conflicts.append(cls._matchspec_from_error_str(words[-1]))
                not_found.append(cls._matchspec_from_error_str(words[start:marker]))
            elif "has constraint" in line and "conflicting with" in line:
                # package libzlib-1.2.11-h4e544f5_1014 has constraint zlib 1.2.11 *_1014
                # conflicting with zlib-1.2.13-h998d150_0
                conflicts.append(cls._matchspec_from_error_str(words[-1]))
            elif "cannot install both pin-" in line and "and pin-" in line:
                # a pin is in conflict with another pin
                pin_a = words[3].rsplit("-", 1)[0]
                pin_b = words[5].rsplit("-", 1)[0]
                conflicts.append(MatchSpec(pin_a))
                conflicts.append(MatchSpec(pin_b))
            elif "is excluded by strict repo priority" in line:
                # package python-3.7.6-h0371630_2 is excluded by strict repo priority
                conflicts.append(cls._matchspec_from_error_str(words[1]))
            elif line == "unsupported request":
                # libmamba v2 has this message for package not found errors
                # we need to double check with the explained problem
                for explained_line in explained_problems.splitlines():
                    explained_line = explained_line.lstrip("│├└─ ").strip()
                    explained_words = explained_line.split()
                    if "does not exist" in explained_line and "which" not in explained_line:
                        end = explained_words.index("does")
                        not_found.append(cls._matchspec_from_error_str(explained_words[:end]))
            else:
                log.debug("! Problem line not recognized: %s", line)

        return {
            "conflicts": {s.name: s for s in conflicts},
            "not_found": {s.name: s for s in not_found},
        }

    def _maybe_raise_for_problems(
        self,
        unsolvable: UnSolvable,
        index: LibMambaIndexHelper,
        out_state: SolverOutputState,
        previous_conflicts: Mapping[str, MatchSpec] = None,
    ) -> None:
        parsed_problems = self._parse_problems(unsolvable, index.db)
        # We allow conda-build (if present) to process the exception early
        self._maybe_raise_for_conda_build(
            {**parsed_problems["conflicts"], **parsed_problems["not_found"]},
            message=self._prepare_problems_message(unsolvable, index.db, out_state),
        )

        unsatisfiable = parsed_problems["conflicts"]
        not_found = parsed_problems["not_found"]
        if not unsatisfiable and not_found:
            if log.isEnabledFor(logging.DEBUG):
                log.debug(
                    "Inferred PackagesNotFoundError %s from conflicts:\n%s",
                    tuple(not_found.keys()),
                    unsolvable.explain_problems(index.db, problems_format_nocolor),
                )
            # This is not a conflict, but a missing package in the channel
            exc = PackagesNotFoundError(tuple(not_found.values()), tuple(index.channels))
            exc.allow_retry = False
            raise exc

        previous = previous_conflicts or {}
        previous_set = set(previous.values())
        current_set = set(unsatisfiable.values())

        diff = current_set.difference(previous_set)
        if len(diff) > 1 and "python" in unsatisfiable:
            # Only report python as conflict if it's the only conflict reported
            # This helps us prioritize neutering for other dependencies first
            unsatisfiable.pop("python")

        if (previous and (previous_set == current_set)) or len(diff) >= 10:
            # We have same or more (up to 10) unsatisfiable now! Abort to avoid recursion
            message = self._prepare_problems_message(unsolvable, index.db, out_state)
            exc = LibMambaUnsatisfiableError(message)
            # do not allow conda.cli.install to try more things
            exc.allow_retry = False
            raise exc
        return unsatisfiable

    def _prepare_problems_message(
        self, unsolvable: UnSolvable, db: Database, out_state: SolverOutputState
    ) -> str:
        message = unsolvable.problems_to_str(db)
        explain = True
        if " - " not in message:
            # This makes 'explain_problems()' crash. Anticipate.
            message = "Failed with empty error message."
            explain = False
        elif "is excluded by strict repo priority" in message:
            # This will cause a lot of warnings until implemented in detail explanations
            log.info("Skipping error explanation. Excluded by strict repo priority.")
            explain = False

        if explain:
            try:
                explained_errors = unsolvable.explain_problems(db, problems_format_auto)
                message += "\n" + explained_errors
            except Exception as exc:
                log.warning("Failed to explain problems", exc_info=exc)
        if out_state.pins and "pin on " in message:  # add info about pins for easier debugging
            pin_message = "Pins seem to be involved in the conflict. Currently pinned specs:\n"
            for _, spec in out_state.pins.items():
                pin_message += f" - {spec}\n"
            message += f"\n\n{pin_message}"
        return message

    def _maybe_raise_for_conda_build(
        self,
        conflicting_specs: Mapping[str, MatchSpec],
        message: str = None,
    ) -> None:
        # TODO: Remove this hack for conda-build compatibility >_<
        # conda-build expects a slightly different exception format
        # good news is that we don't need to retry much, because all
        # conda-build envs are fresh - if we found a conflict, we report
        # right away to let conda build handle it
        if not self._called_from_conda_build():
            return
        if not conflicting_specs:
            return
        from .conda_build_exceptions import ExplainedDependencyNeedsBuildingError

        # the patched index should contain the arch we are building this env for
        # if the index is empty, we default to whatever platform we are running on
        subdir = next((subdir for subdir in self.subdirs if subdir != "noarch"), context.subdir)
        exc = ExplainedDependencyNeedsBuildingError(
            packages=list(conflicting_specs.keys()),
            matchspecs=list(conflicting_specs.values()),
            subdir=subdir,
            explanation=message,
        )
        raise exc

    # endregion

    # region General helpers
    ########################

    def _log_info(self) -> None:
        log.info("conda version: %s", _conda_version)
        log.info("conda-libmamba-solver version: %s", __version__)
        log.info("libmambapy version: %s", mamba_version())
        log.info("Target prefix: %r", self.prefix)
        log.info("Command: %s", sys.argv)

    def _called_from_conda_build(self) -> bool:
        """
        conda build calls the solver via `conda.plan.install_actions`, which
        overrides Solver._index (populated in the classic solver, but empty for us)
        with a custom index. We can use this to detect whether conda build is in use
        and apply some compatibility fixes.
        """
        return (
            # conda_build.environ.get_install_actions will always pass a custom 'index'
            # which conda.plan.install_actions uses to override our null Solver._index
            # NB: `is not None`, NOT truthiness. A lazy conda Index is a UserDict:
            #     truthiness calls len(index.data) and realizes every PackageRecord
            #     in the index. See conda/conda-build#4961.
            getattr(self, "_index", None) is not None
            # Is conda build in use? In that case, it should have been imported
            and "conda_build" in sys.modules
            # Confirm conda_build.environ's 'get_install_actions' and conda.plan's
            # 'install_actions' are in the call stack. We don't check order or
            # contiguousness, but what are the chances at this point...?
            # frame[3] contains the name of the function in that frame of the stack
            and {"install_actions", "get_install_actions"} <= {frame[3] for frame in stack()}
        )

    def _check_spec_compat(self, spec: MatchSpec | None) -> MatchSpec | None:
        if spec is None:
            return
        spec_fields = {}
        for field in spec.FIELD_NAMES:
            value = spec.get_raw_value(field)
            if value is None:
                continue
            if field == "channel":
                if str(value) == "<unknown>":
                    continue
                if not getattr(value, "name", ""):
                    # channels like http://localhost:8000 don't have a name
                    # this makes mamba choke so we should skip it
                    # however the subdir is still useful information; keep it!
                    if getattr(value, "platform", ""):
                        spec_fields["subdir"] = value.platform
                    continue
            spec_fields[field] = value
        return MatchSpec(**spec_fields)

    def _conda_spec_to_libmamba_spec(self, spec: MatchSpec) -> LibmambaMatchSpec:
        return LibmambaMatchSpec.parse(str(spec))

    @staticmethod
    def _fix_version_field_for_conda_build(spec: MatchSpec) -> MatchSpec:
        """Fix taken from mambabuild"""
        if spec.version:
            only_dot_or_digit_re = re.compile(r"^[\d\.]+$")
            version_str = str(spec.version)
            if re.match(only_dot_or_digit_re, version_str):
                spec_fields = spec.conda_build_form().split()
                if version_str.count(".") <= 1:
                    spec_fields[1] = version_str + ".*"
                else:
                    spec_fields[1] = version_str + "*"
                return MatchSpec(" ".join(spec_fields))
        return spec

    @staticmethod
    def _matchspec_from_error_str(spec: str | Sequence[str]) -> MatchSpec:
        try:
            if isinstance(spec, str):
                name, version, build = spec.rsplit("-", 2)
                return MatchSpec(name=name, version=version, build=build)
            else:
                words = [word.rstrip(",") for word in spec]
                # libsolv keeps bracket fields in the last word: dep >=1.0,<2[build_number=">=2"]
                words[-1], _, brackets = words[-1].partition("[")
                kwargs = {"name": words[0]}
                if len(words) >= 2 and words[1] != "=*":
                    if words[1].startswith("==") or not words[1].startswith("="):
                        kwargs["version"] = words[1]
                    else:
                        kwargs["version"] = words[1][1:] + ".*"
                if len(words) == 3 and words[2] != "*":
                    kwargs["build"] = words[2]
                if brackets:
                    return MatchSpec(f"{words[0]}[{brackets}", **kwargs)
                return MatchSpec(**kwargs)
        except Exception as exc:
            raise ValueError(f"Could not parse spec: {spec}") from exc

    def _maybe_ignore_current_repodata(self) -> str:
        is_repodata_fn_set = False
        for config in context.collect_all().values():
            for key, value in config.items():
                if key == "repodata_fns" and value:
                    is_repodata_fn_set = True
                    break
        if self._repodata_fn == "current_repodata.json" and not is_repodata_fn_set:
            log.debug(
                "Ignoring repodata_fn='current_repodata.json', defaulting to %s",
                REPODATA_FN,
            )
            return REPODATA_FN
        return self._repodata_fn

    def _max_attempts(self, in_state: SolverInputState, default: int = 1) -> int:
        from_env_var = os.environ.get("CONDA_LIBMAMBA_SOLVER_MAX_ATTEMPTS")
        installed_count = len(in_state.installed)
        if from_env_var:
            try:
                max_attempts_from_env = int(from_env_var)
            except ValueError:
                raise CondaValueError(
                    f"CONDA_LIBMAMBA_SOLVER_MAX_ATTEMPTS='{from_env_var}'. Must be int."
                )
            if max_attempts_from_env < 1:
                raise CondaValueError(
                    f"CONDA_LIBMAMBA_SOLVER_MAX_ATTEMPTS='{max_attempts_from_env}'. Must be >=1."
                )
            elif not installed_count and not in_state.history:
                return 1
            elif installed_count and max_attempts_from_env > installed_count:
                log.warning(
                    "CONDA_LIBMAMBA_SOLVER_MAX_ATTEMPTS='%s' is higher than the number of "
                    "installed packages (%s). Using that one instead.",
                    max_attempts_from_env,
                    installed_count,
                )
                return installed_count
            else:
                return max_attempts_from_env
        elif in_state.update_modifier.FREEZE_INSTALLED and installed_count:
            # this the default, but can be overriden with --update-specs
            # we cap at MAX_SOLVER_ATTEMPTS_CAP attempts to avoid things
            # getting too slow in large environments
            return min(self.MAX_SOLVER_ATTEMPTS_CAP, installed_count)
        else:
            return default

    def _notify_conda_outdated(
        self,
        link_precs: Iterable[PackageRecord],
        index: LibMambaIndexHelper | None = None,
        final_state: Iterable[PackageRecord] | None = None,
    ) -> None:
        """
        We are overriding the base class implementation, which gets called in
        Solver.solve_for_diff() once 'link_precs' is available. However, we
        are going to call it before (in .solve_final_state(), right after the solve).
        That way we can reuse the IndexHelper and SolverOutputState instances we have
        around, which contains the channel and env information we need, before losing them.
        """
        if index is None and final_state is None:
            # The parent class 'Solver.solve_for_diff()' method will call this method again
            # with only 'link_precs' as the argument, because that's the original method signature.
            # We have added two optional kwargs (index and final_state) so we can call this method
            # earlier, in .solve_final_state(), while we still have access to the index helper
            # (which allows us to query the available packages in the channels quickly, without
            # reloading the channels with conda) and the final_state (which gives the list of
            # packages to be installed). So, if both index and final_state are None, we return
            # because that means that the method is being called from .solve_for_diff() and at
            # that point we will have already called it from .solve_for_state().
            return
        if not context.notify_outdated_conda or context.quiet:
            # This check can be silenced with a specific option in the context or in quiet mode
            return

        prefix_data = PrefixData(context.root_prefix)
        current_conda_prefix_rec = prefix_data.get("conda", None)

        if not current_conda_prefix_rec:
            # We are checking whether conda can be found in the environment conda is
            # running from. Unless something is really wrong, this should never happen.
            return

        channel_name = current_conda_prefix_rec.channel.canonical_name
        if channel_name in (UNKNOWN_CHANNEL, "@", "<develop>", "pypi"):
            channel_name = "defaults"

        # only check the loaded index if it contains the channel conda should come from
        # otherwise ignore
        index_channels = {getattr(chn, "canonical_name", chn) for chn in index.channels}
        if channel_name not in index_channels:
            return

        # we only want to check if a newer conda is available in the channel we installed it from
        conda_newer_str = f"{channel_name}::conda>{_conda_version}"
        conda_newer_spec = MatchSpec(conda_newer_str)

        # if target prefix is the same conda is running from
        # maybe the solution we are proposing already contains
        # an updated conda! in that case, we don't need to check further
        if paths_equal(self.prefix, context.conda_prefix):
            if any(conda_newer_spec.match(record) for record in final_state):
                return

        # check if the loaded index contains records that match a more recent conda version
        conda_newer_records = index.search(conda_newer_str)

        # print instructions to stderr if we found a newer conda
        if conda_newer_records:
            newest = max(conda_newer_records, key=lambda x: VersionOrder(x.version))
            if prefix_data.get("conda-self", None):
                conda_update_message = "conda self update"
            else:
                conda_update_message = f"conda update -n base -c {channel_name} conda"
                if prefix_data.is_frozen():
                    conda_update_message += " --override-frozen"

            print(
                dedent(
                    f"""

                    ==> WARNING: A newer version of conda exists. <==
                        current version: {_conda_version}
                        latest version: {newest.version}

                    Please update conda by running

                        $ {conda_update_message}

                    """
                ),
                file=sys.stderr,
            )

    # endregion
