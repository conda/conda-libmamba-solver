# Copyright (C) 2022 Anaconda, Inc
# Copyright (C) 2023 conda
# SPDX-License-Identifier: BSD-3-Clause
"""
This module provides a convenient interface between `libmamba.Solver`
and conda's `PrefixData`. In other words, it allows to expose channels
loaded in `conda` to the `libmamba` machinery without using the
`libmamba` networking stack.

Internally, the `libmamba`'s index is made of:

- A 'Pool' object, exposed to libsolv.
- The pool is made of `Repo` objects.
- Each repo corresponds to a repodata.json file.
- Each repodata comes from a channel+subdir combination.

Some notes about channels
-------------------------

In a way, conda channels are an abstraction over a collection of
channel subdirs. For example, when the user wants 'conda-forge', it
actually means 'repodata.json' files from the configured platform subdir
and 'noarch'. Some channels are actually 'MultiChannel', which provide
a collection of channels. The most common example is 'defaults', which
includes 'main', 'r' and 'msys2'.

So, for conda-forge on Linux amd64 we get:

- https://conda.anaconda.org/conda-forge/linux-64
- https://conda.anaconda.org/conda-forge/noarch

For defaults on macOS with Apple Silicon (M1 and friends):

- https://repo.anaconda.org/main/osx-arm64
- https://repo.anaconda.org/main/noarch
- https://repo.anaconda.org/r/osx-arm64
- https://repo.anaconda.org/r/noarch
- https://repo.anaconda.org/msys2/osx-arm64
- https://repo.anaconda.org/msys2/noarch

However, users will just say 'defaults' or 'conda-forge', for convenience.
This means that we need to deal with several formats of channel information,
which ultimately lead to a collection of subdir-specific URLs:

- Channel names from the CLI or configuration files / env-vars
- Channel URLs if names are not available (channel not served in anaconda.org)
- conda.models.channel.Channel objects

Their origins can be:

- Specified by the user on the command-line (-c arguments)
- Specified by the configuration files (.condarc) or environment vars (context object)
- Added from channel-specific MatchSpec (e.g. `conda-forge::python`)

Also note that a channel URL might have authentication in the form:

- https://user:password@server.com/channel
- https://server.com/t/your_token_goes_here/channel

Finally, a channel can be mounted in a local directory and referred to via
a regular path, or a file:// URL, with or without normalization on Windows.

The approach
------------
We pass the subdir-specific, authenticated URLs to conda's 'SubdirData.repo_patch',
which download the JSON files but do not process them to PackageRecords.
Once the cache has been populated, we can instantiate 'libmamba.Repo' objects directly.
We maintain a map of subdir-specific URLs to `conda.model.channel.Channel`
and `libmamba.Repo` objects.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from functools import cached_property, partial
from pathlib import Path
from typing import TYPE_CHECKING

from conda.base.constants import KNOWN_SUBDIRS, REPODATA_FN, ChannelPriority
from conda.base.context import context
from conda.common.compat import on_win
from conda.common.io import DummyExecutor, ThreadLimitedThreadPoolExecutor, time_recorder
from conda.common.url import path_to_url, remove_auth, split_anaconda_token
from conda.core.package_cache_data import PackageCacheData
from conda.core.subdir_data import SubdirData
from conda.exceptions import UnavailableInvalidChannel
from conda.models.channel import Channel
from conda.models.match_spec import MatchSpec
from conda.models.records import PackageRecord
from conda.models.version import VersionOrder
from libmambapy import MambaNativeException, Query
from libmambapy.solver.libsolv import (
    Database,
    PackageTypes,
    PipAsPythonDependency,
    Priorities,
    RepodataOrigin,
)
from libmambapy.specs import (
    Channel as LibmambaChannel,
)
from libmambapy.specs import (
    ChannelResolveParams,
    CondaURL,
    NoArchType,
    PackageInfo,
)

from .mamba_utils import logger_callback, mamba_version

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from typing import Any, Literal

    from conda.common.path import PathsType
    from conda.core.exclude_newer import ExcludeNewerPolicy
    from conda.gateways.repodata import RepodataState
    from conda.gateways.shards import BuildRepodataSubset
    from conda.gateways.shards.typing import Shards as ShardBase
    from libmambapy import QueryResult
    from libmambapy.solver.libsolv import RepoInfo

    from .shards_typing import PackageRecordDict
    from .state import SolverInputState


log = logging.getLogger(f"conda.{__name__}")


# Year 9999 in seconds. Larger timestamps are treated as milliseconds.
MAX_SECONDS_TIMESTAMP = 253402300799


@dataclass
class _ChannelRepoInfo:
    "A dataclass mapping conda Channels, libmamba Repos and URLs"

    channel: Channel | None
    repo: RepoInfo
    url_w_cred: str
    url_no_cred: str

    @property
    def canonical_name(self) -> str:
        if self.channel:
            return self.channel.canonical_name
        url_parts = self.url_no_cred.split("/")
        if url_parts[-1] in KNOWN_SUBDIRS:
            return url_parts[-2]
        return url_parts[-1]


def _is_sharded_repodata_enabled():
    """
    Flag to see whether we should check for sharded repodata.
    """
    # TODO this is referenced in the conda tests. Keeping here for compat.
    return True


_SUPPORTS_PYTHON_SITE_PACKAGES = hasattr(PackageInfo, "python_site_packages_path")


def _package_info_from_package_dict(
    record: PackageRecordDict,
    filename: str,
    url: str,
    channel_id: str,
    add_pip_as_python_dependency=False,
) -> PackageInfo:
    """
    Build libmamba PackageInfo from an unprocessed repodata "packages", "packages.conda" entry.
    """
    if (noarch := record.get("noarch")) in ("python", "generic"):
        noarch = NoArchType(noarch.title())
    else:
        noarch = NoArchType("No")
    # include the python_site_packages_path attribute if libmambapy includes support
    if _SUPPORTS_PYTHON_SITE_PACKAGES:
        extra = {
            "python_site_packages_path": record.get("python_site_packages_path") or "",
        }
    else:
        extra = {}

    # the dict has not been "enriched" with channel, subdir, url, filename

    # channel examples
    # 'https://repo.anaconda.com/pkgs/main'
    # Channel("pkgs/main"), Channel('@')

    # package_url examples, full URL to package or "" for a virtual package,
    # possibly a local package

    # filename, the key from repodata

    track_features = record.get("track_features") or []
    # track_features can be stored as a space- or comma-separated string
    if track_features and isinstance(track_features, str):
        track_features = track_features.replace(" ", ",").split(",")
        track_features = list(f for f in (ff.strip() for ff in track_features) if f)

    # Build depends list and append pip if conditions are met
    depends = list(record.get("depends") or [])
    if (
        add_pip_as_python_dependency
        and record["name"] == "python"
        and record["version"].startswith(("2.", "3."))
    ):
        depends.append("pip")

    timestamp_ms = record.get("timestamp") or 0
    if timestamp_ms < MAX_SECONDS_TIMESTAMP:
        timestamp_ms *= 1000

    return PackageInfo(
        name=record["name"],
        version=record["version"],
        build_string=record.get("build", ""),
        build_number=record.get("build_number", 0),
        channel=channel_id,
        package_url=url,
        platform=record.get("subdir") or "",
        filename=filename,
        license=record.get("license") or "",  # does the solver use this?
        md5=record.get("md5") or "",
        sha256=record.get("sha256") or "",
        track_features=track_features,
        # conda can have list or tuple, but libmamba only accepts lists
        depends=depends,
        constrains=list(record.get("constrains") or []),
        defaulted_keys=list(record.get("defaulted_keys") or []),
        noarch=noarch,
        size=record.get("size") or 0,
        timestamp=int(timestamp_ms),
        **extra,
    )


class LibMambaIndexHelper:
    """
    Interface between conda and libmamba for the purpose of building the "index".
    The index is the collection of package records that can be part of a solution.
    It is built by collecting all the repodata.json files from channels and their
    subdirs. For existing environments, the installed packages are also added to
    the index (this helps with simplifying solutions and outputs). The local cache
    can also be added as a "channel", which is useful in offline mode or with no
    channels configured.
    """

    def __init__(
        self,
        channels: Iterable[Channel],
        subdirs: Iterable[str] = (),
        repodata_fn: str = REPODATA_FN,
        installed_records: Iterable[PackageRecord] = (),
        pkgs_dirs: PathsType = (),
        in_state: SolverInputState | None = None,
        *,
        build_repodata_subset: BuildRepodataSubset | None = None,
        exclude_newer_policy: ExcludeNewerPolicy | None = None,
    ):
        platform_less_channels: list[Channel] = []
        for channel in channels:
            if channel.platform:
                # When .platform is defined, .urls() will ignore subdirs kw. Remove!
                log.info(
                    "Platform-aware channels are not supported. "
                    "Ignoring platform %s from channel %s. "
                    "Use subdirs keyword if necessary.",
                    channel.platform,
                    channel,
                )
                channel = Channel(**{k: v for k, v in channel.dump().items() if k != "platform"})
            platform_less_channels.append(channel)
        self.channels = platform_less_channels
        self.subdirs = subdirs or context.subdirs
        self.repodata_fn = repodata_fn
        self.in_state = in_state
        self._add_pip_as_python_dependency = context.add_pip_as_python_dependency
        self.build_repodata_subset = build_repodata_subset
        if exclude_newer_policy is None:
            from conda.core.exclude_newer import ExcludeNewerPolicy

            exclude_newer_policy = ExcludeNewerPolicy()
        self.exclude_newer_policy = exclude_newer_policy
        self._use_python_exclude_newer_filter = (
            self.exclude_newer_policy.active and self._exclude_newer_timestamp is None
        )
        self.db = self._init_db()

        self.repos: list[_ChannelRepoInfo] = self._load_channels()
        if pkgs_dirs:
            self.repos.extend(self._load_pkgs_cache(pkgs_dirs))
        if installed_records:
            self.repos.append(self._load_installed(installed_records))
        self._set_repo_priorities()

        # These are to support lazy self.repos, but it's not currently lazy.
        self._pkgs_dirs = pkgs_dirs
        self._installed_records = installed_records

    @classmethod
    def from_platform_aware_channel(cls, channel: Channel) -> LibMambaIndexHelper:
        if not channel.platform:
            raise ValueError(f"Channel {channel} must define 'platform' attribute.")
        subdir = channel.platform
        channel = Channel(**{k: v for k, v in channel.dump().items() if k != "platform"})
        return cls(channels=(channel,), subdirs=(subdir,))

    def n_packages(
        self,
        repos: Iterable[RepoInfo] | None = None,
        filter_: Callable | None = None,
    ) -> int:
        repos = repos or [repo_info.repo for repo_info in self.repos]
        count = 0
        for repo in repos:
            if filter_:
                for pkg in self.db.packages_in_repo(repo):
                    if filter_(pkg):
                        count += 1
            else:
                count += len(self.db.packages_in_repo(repo))
        return count

    def reload_channel(self, channel: Channel) -> None:
        urls = {}
        for url in channel.urls(with_credentials=False, subdirs=self.subdirs):
            for repo_info in self.repos:
                if repo_info.url_no_cred == url:
                    log.debug("Reloading repo %s", repo_info.url_no_cred)
                    urls[repo_info.url_w_cred] = channel
                    self.db.remove_repo(repo_info.repo)
        for new_repo_info in self._load_channels(urls, try_solv=False):
            for repo_info in self.repos:
                if repo_info.url_no_cred == new_repo_info.url_no_cred:
                    repo_info.repo = new_repo_info.repo
        self._set_repo_priorities()

    def _init_db(self) -> Database:
        custom_channels = {
            # Add custom channels as a workaround for this weird conda behavior
            # See https://github.com/conda/conda/issues/13501
            **{c.name: c for c in self.channels if c.location != context.channel_alias.location},
            **context.custom_channels,
        }
        custom_channels = {
            name: LibmambaChannel(
                url=CondaURL.parse(channel.base_url.replace(" ", "%20")),
                display_name=name,
                platforms=set(self.subdirs),
            )
            for (name, channel) in custom_channels.items()
            if channel.base_url
        }
        custom_multichannels = {
            channel_name: [
                custom_channels.get(
                    channel.name,
                    LibmambaChannel(
                        url=CondaURL.parse(channel.base_url.replace(" ", "%20")),
                        display_name=channel.name,
                        platforms=set(self.subdirs),
                    ),
                )
                for channel in channels
                if channel.base_url
            ]
            for channel_name, channels in context.custom_multichannels.items()
        }
        params = ChannelResolveParams(
            platforms=set(self.subdirs),
            channel_alias=CondaURL.parse(str(context.channel_alias)),
            custom_channels=ChannelResolveParams.ChannelMap(custom_channels),
            custom_multichannels=ChannelResolveParams.MultiChannelMap(custom_multichannels),
            home_dir=str(Path.home()),
            current_working_dir=os.getcwd(),
        )
        db_kwargs = {}
        if (exclude_newer_timestamp := self._exclude_newer_timestamp) is not None:
            db_kwargs["exclude_newer_timestamp"] = exclude_newer_timestamp
        db = Database(params, **db_kwargs)
        db.set_logger(logger_callback)
        return db

    @cached_property
    def _exclude_newer_timestamp(self) -> int | None:
        """Return the resolved global cutoff as a Unix timestamp for libmambapy."""
        if (
            self.exclude_newer_policy.global_cutoff is None
            or self.exclude_newer_policy.has_channel_overrides
            or self.exclude_newer_policy.has_package_overrides
            or VersionOrder(mamba_version()) < VersionOrder("2.9.0")
        ):
            return None
        return int(self.exclude_newer_policy.global_cutoff)

    def _load_channels(
        self,
        urls_to_channel: dict[str, Channel] | None = None,
        try_solv: bool = True,
    ) -> list[_ChannelRepoInfo]:
        if urls_to_channel is None:
            urls_to_channel = self._channel_urls(self.subdirs, self.channels)

        urls_to_channel = self._encoded_urls_to_channels(urls_to_channel)

        # Prefer sharded repodata loading if enabled
        if self.in_state and self.build_repodata_subset:
            # _load_channel_repo_info_shards() must return ChannelRepoInfo
            # matching the key order of urls_to_channel:
            channel_repos_info = self._load_channel_repo_info_shards(urls_to_channel)
            if channel_repos_info is not None:
                return channel_repos_info
            log.debug("No sharded channels available. Fall back to non-sharded path.")

        # Classic "monolithic repodata.json" path
        return self._load_channel_repo_info_json(urls_to_channel, try_solv)

    def _load_channel_repo_info_shards(
        self, urls_to_channel: dict[str, Channel]
    ) -> list[_ChannelRepoInfo] | None:
        """
        Load repository information from sharded repodata cache.
        """
        if self.build_repodata_subset is None:  # typing
            return None
        # make a subset of possible dependencies
        root_packages = (*self.in_state.installed.keys(), *self.in_state.requested)
        channel_data = self.build_repodata_subset(root_packages, urls_to_channel)
        if channel_data is None:
            return  # caller should fall back to repodata.json

        channel_repo_infos = self._load_repo_info_from_repodata_dict(channel_data)

        return channel_repo_infos

    def _load_channel_repo_info_json(
        self, urls_to_channel: dict[str, Channel], try_solv: bool
    ) -> list[_ChannelRepoInfo]:
        """
        Load repository information from repodata.json files.
        """
        urls_to_json_path_and_state = self._fetch_repodata_jsons(tuple(urls_to_channel.keys()))

        channel_repo_infos = []
        for url_w_cred, (json_path, state) in urls_to_json_path_and_state.items():
            url_no_token, _ = split_anaconda_token(url_w_cred)
            url_no_cred = remove_auth(url_no_token)
            repo = self._load_repo_info_from_json_path(
                json_path,
                url_no_cred,
                state,
                try_solv=(try_solv and not self.in_state),
            )
            channel_repo_infos.append(
                _ChannelRepoInfo(
                    channel=urls_to_channel[url_w_cred],
                    repo=repo,
                    url_w_cred=url_w_cred,
                    url_no_cred=url_no_cred,
                )
            )
        return channel_repo_infos

    @staticmethod
    def _channel_urls(subdirs: Iterable[str], channels: list[Channel]) -> dict[str, Channel]:
        "Map authenticated URLs to channel objects."
        # class method for testing etc.
        urls = {}
        seen_noauth = set()
        channels_with_subdirs = []
        for channel in channels:
            for url in channel.urls(with_credentials=True, subdirs=subdirs):
                channels_with_subdirs.append(Channel(url))
        for channel in channels_with_subdirs:
            noauth_urls = [
                url for url in channel.urls(with_credentials=False) if url.endswith(channel.subdir)
            ]
            if seen_noauth.issuperset(noauth_urls):
                continue
            auth_urls = [
                url.replace(" ", "%20")
                for url in channel.urls(with_credentials=True)
                if url.endswith(tuple(subdirs))
            ]
            if noauth_urls != auth_urls:  # authed channel always takes precedence
                urls.update({url: channel for url in auth_urls})
                seen_noauth.update(noauth_urls)
                continue
            # at this point, we are handling an unauthed channel; in some edge cases,
            # an auth'd variant of the same channel might already be present in `urls`.
            # we only add them if we haven't seen them yet
            for url in noauth_urls:
                if url not in seen_noauth:
                    urls[url] = channel
                    seen_noauth.add(url)
        return urls

    @staticmethod
    def _encoded_urls_to_channels(urls_to_channel: dict[str, Channel]) -> dict[str, Channel]:
        """
        Return copy of urls_to_channel with %-encoded spaces.

        Usage: _encoded_urls_to_channels(_channel_urls(subdirs, channels))
        """
        # conda.common.url.path_to_url does not %-encode spaces
        encoded_urls_to_channel: dict[str, Channel] = {}
        for url, channel in urls_to_channel.items():
            if url.startswith("file://"):
                url = url.replace(" ", "%20")
            encoded_urls_to_channel[url] = channel
        return encoded_urls_to_channel

    def _fetch_repodata_jsons(self, urls: Iterable[str]) -> dict[str, tuple[str, RepodataState]]:
        Executor = (
            DummyExecutor
            if context.debug or context.repodata_threads == 1
            else partial(ThreadLimitedThreadPoolExecutor, max_workers=context.repodata_threads)
        )
        with Executor() as executor:
            return {
                url: (str(path), state)
                for (url, path, state) in executor.map(self._fetch_one_repodata_json, urls)
            }

    def _fetch_one_repodata_json(self, url: str) -> tuple[str, os.PathLike, RepodataState]:
        channel = Channel.from_url(url)
        if not channel.subdir:
            raise ValueError("Channel URLs must specify a subdir!")

        if "PYTEST_CURRENT_TEST" in os.environ:
            # Workaround some testing issues - TODO: REMOVE
            # Fix conda.testing.helpers._patch_for_local_exports by removing last line
            for key, cached in list(SubdirData._cache_.items()):
                if not isinstance(key, tuple):
                    continue  # should not happen, but avoid IndexError just in case
                if key[:2] == (url, self.repodata_fn) and cached._mtime == float("inf"):
                    del SubdirData._cache_[key]
            # /Workaround

        subdir_data = SubdirData(channel, repodata_fn=self.repodata_fn)
        if context.offline or context.use_index_cache:
            # This might not exist (yet, anymore), but that's ok because we'll check
            # for existence later and safely ignore if needed
            json_path = subdir_data.cache_path_json
            state = subdir_data.repo_cache.load_state()
        else:
            # TODO: This method loads reads the whole JSON file (does not parse)
            try:
                json_path, state = subdir_data.repo_fetch.fetch_latest_path()
            except UnavailableInvalidChannel:
                if subdir_data.repodata_fn == REPODATA_FN:
                    raise
                # Match SubdirData._load() without parsing package records.
                subdir_data.repodata_fn = REPODATA_FN
                json_path, state = subdir_data.repo_fetch.fetch_latest_path()
        return url, json_path, state

    def _load_repo_info_from_json_path(
        self, json_path: str, channel_url: str, state: RepodataState | None, try_solv: bool = True
    ) -> RepoInfo | None:
        if try_solv and on_win:
            # .solv loading is so slow on Windows is not even worth it. Use JSON instead.
            # https://github.com/mamba-org/mamba/pull/2753#issuecomment-1739122830
            log.debug("Overriding truthy 'try_solv' as False on Windows for performance reasons.")
            try_solv = False
        # libmamba does not apply the cutoff when loading a serialized repository.
        if self._exclude_newer_timestamp is not None:
            try_solv = False
        json_path = Path(json_path)
        solv_path = json_path.with_suffix(".solv")
        if state:
            repodata_origin = RepodataOrigin(url=channel_url, etag=state.etag, mod=state.mod)
        else:
            repodata_origin = None
        channel = Channel(channel_url)
        channel_id = self._channel_to_id(channel)
        if self._use_python_exclude_newer_filter:
            return self._load_repo_info_from_filtered_json_path(
                json_path,
                channel_url,
                channel_id,
            )

        if try_solv and repodata_origin:
            try:
                log.debug(
                    "Loading %s (%s) from SOLV repodata at %s", channel_id, channel_url, solv_path
                )
                return self.db.add_repo_from_native_serialization(
                    path=str(solv_path),
                    expected=repodata_origin,
                    channel_id=channel_id,
                    add_pip_as_python_dependency=PipAsPythonDependency(
                        context.add_pip_as_python_dependency
                    ),
                )
            except Exception as exc:
                log.debug("Failed to load from SOLV. Trying JSON.", exc_info=exc)
        try:
            log.debug(
                "Loading %s (%s) from JSON repodata at %s", channel_id, channel_url, json_path
            )
            repo = self.db.add_repo_from_repodata_json(
                path=str(json_path),
                url=channel_url,
                channel_id=channel_id,
                add_pip_as_python_dependency=PipAsPythonDependency(
                    context.add_pip_as_python_dependency
                ),
                package_types=(
                    PackageTypes.TarBz2Only
                    if context.use_only_tar_bz2
                    else PackageTypes.CondaOrElseTarBz2
                ),
            )
        except MambaNativeException as exc:
            if "does not exist" in str(exc) and context.offline:
                # Ignore errors in offline mode. This is needed to pass
                # tests/test_create.py::test_offline_with_empty_index_cache.
                # In offline mode, with no repodata cache available, conda can still
                # create a channel from the pkgs/ content. For that to work, we must
                # not error out this early. If the package is still not found, the solver
                # will complain that the package cannot be found.
                log.warning("Could not load repodata for %s.", channel_id)
                log.debug("Ignored MambaNativeException in offline mode: %s", exc, exc_info=exc)
                return None
            raise exc
        if try_solv and repodata_origin:
            try:
                self.db.native_serialize_repo(
                    repo=repo, path=str(solv_path), metadata=repodata_origin
                )
            except MambaNativeException as exc:
                log.debug("Ignored SOLV writing error for %s", channel_id, exc_info=exc)
        return repo

    def _load_repo_info_from_filtered_json_path(
        self,
        json_path: Path,
        channel_url: str,
        channel_id: str,
    ) -> RepoInfo | None:
        import json

        try:
            repodata = json.loads(json_path.read_text())
        except FileNotFoundError:
            if context.offline:
                log.warning("Could not load repodata for %s.", channel_id)
                return None
            raise

        # Like libmamba, take CEP-15's base_url as absolute when repodata sets one.
        base_url = repodata.get("info", {}).get("base_url") or channel_url
        base_url = f"{base_url.rstrip('/')}/"
        file_policy = self._exclude_newer_file_policy(channel_url, base_url)
        packages = []
        for package_group in ("packages", "packages.conda"):
            for filename, record in repodata.get(package_group, {}).items():
                own_url = record.get("url")
                package_url = own_url or f"{base_url}{filename}"
                # A record's own URL may be on a host that a channel override names.
                if not self._record_allowed(
                    record, filename, channel_url, package_url, None if own_url else file_policy
                ):
                    continue
                packages.append(
                    _package_info_from_package_dict(
                        record,
                        filename,
                        url=package_url,
                        channel_id=channel_id,
                        add_pip_as_python_dependency=self._add_pip_as_python_dependency,
                    )
                )

        return self.db.add_repo_from_packages(
            packages=packages,
            name=channel_url,
            add_pip_as_python_dependency=PipAsPythonDependency(
                context.add_pip_as_python_dependency
            ),
        )

    def _record_allowed(
        self,
        record: PackageRecordDict,
        filename: str,
        channel_url: str,
        package_url: str,
        file_policy: ExcludeNewerPolicy | None = None,
    ) -> bool:
        if file_policy is not None:
            return file_policy.should_include(record)
        return self.exclude_newer_policy.should_include(
            {
                **record,
                "channel": channel_url,
                "fn": record.get("fn") or filename,
                "url": package_url,
            }
        )

    def _exclude_newer_file_policy(
        self, channel_url: str, base_url: str
    ) -> ExcludeNewerPolicy | None:
        """
        Resolve the exclude-newer channel overrides once for a repodata file.

        conda matches channel overrides by parsing a Channel from each record's
        URL, which costs ~30us per record. Records downloaded from ``base_url``
        all match the same plain selectors, so resolve those once and leave the
        package overrides and timestamps to the per-record check. A URL glob can
        match a single package URL, so it needs the full per-record check.
        """
        policy = self.exclude_newer_policy
        if any(cutoff.selector.url_pattern for cutoff in policy.channel_cutoffs):
            return None
        return replace(
            policy,
            global_cutoff=policy._cutoff_for_record({"channel": channel_url, "url": base_url}),
            channel_cutoffs=(),
        )

    def _channel_to_id(self, channel: Channel):
        channel_id = channel.canonical_name
        if channel_id in context.custom_multichannels:
            # In multichannels, the canonical name of a "subchannel" is the multichannel name
            # which makes it ambiguous for `channel::specs`. In those cases, take the channel
            # regular name; e.g. for repo.anaconda.com/pkgs/main, do not take defaults, but
            # pkgs/main instead.
            channel_id = channel.name
        return channel_id

    def _load_installed(self, records: Iterable[PackageRecord]) -> _ChannelRepoInfo:
        packages = [self._package_info_from_package_record(record) for record in records]
        # The native cutoff applies to every repository, including the installed one.
        if self._exclude_newer_timestamp is not None:
            for package in packages:
                package.timestamp = 0
        repo = self.db.add_repo_from_packages(
            packages=packages,
            name="installed",
            add_pip_as_python_dependency=PipAsPythonDependency.No,
        )
        self.db.set_installed_repo(repo)
        return _ChannelRepoInfo(
            channel=None, repo=repo, url_w_cred="installed", url_no_cred="installed"
        )

    def _load_pkgs_cache(self, pkgs_dirs: PathsType) -> list[RepoInfo]:
        repos = []
        for path in pkgs_dirs:
            package_cache_data = PackageCacheData(path)
            package_cache_data.load()
            packages = [
                self._package_info_from_package_record(record)
                for record in package_cache_data.values()
            ]
            repo = self.db.add_repo_from_packages(packages=packages, name=path)
            # path_to_url does not %-encode spaces
            path_as_url = path_to_url(path).replace(" ", "%20")
            repos.append(
                _ChannelRepoInfo(
                    channel=None, repo=repo, url_w_cred=path_as_url, url_no_cred=path_as_url
                )
            )
        return repos

    @time_recorder(module_name=__name__)
    def _load_repo_info_from_repodata_dict(
        self, repodata_subset: dict[str, ShardBase]
    ) -> list[_ChannelRepoInfo]:
        """
        Load repository information from deserialized repodata.json-like
        structures.
        """
        repos = []
        # Policy state is fixed for the whole load; don't re-evaluate it per record.
        filter_records = self.exclude_newer_policy.active
        native_cutoff = self._exclude_newer_timestamp
        for channel_url, shardlike in repodata_subset.items():
            # Channels are already expanded to per-subdir URLs by the caller.
            # Reconstruct Channel object to get channel_id for the solver.
            channel_object = Channel(channel_url)
            channel_id = self._channel_to_id(channel_object)
            # must be appropriate for string concatenation:
            base_url = shardlike.base_url
            # Shard records always download from base_url, never from their own URL.
            file_policy = (
                self._exclude_newer_file_policy(channel_url, base_url) if filter_records else None
            )

            packages = []
            for filename, record in shardlike.iter_records():
                package_url = f"{base_url}{filename}"
                # PackageInfo does not carry the preferred indexed timestamp.
                if filter_records and not self._record_allowed(
                    record, filename, channel_url, package_url, file_policy
                ):
                    continue
                package = _package_info_from_package_dict(
                    record,
                    filename,
                    url=package_url,
                    channel_id=channel_id,
                    add_pip_as_python_dependency=self._add_pip_as_python_dependency,
                )
                if native_cutoff is not None:
                    # Clear only timestamps libmamba would exclude: it also uses them to
                    # pick between builds, and conda copies them into repodata_record.json.
                    seconds = package.timestamp
                    if seconds > MAX_SECONDS_TIMESTAMP:  # libmamba's milliseconds rule
                        seconds //= 1000
                    if seconds > native_cutoff:
                        package.timestamp = 0
                packages.append(package)

            repo = self.db.add_repo_from_packages(
                packages=packages,
                name=channel_url,
                add_pip_as_python_dependency=PipAsPythonDependency(
                    context.add_pip_as_python_dependency
                ),
            )
            repos.append(
                _ChannelRepoInfo(
                    channel=channel_object,
                    repo=repo,
                    url_w_cred=channel_url,
                    url_no_cred=channel_url,
                )
            )

        return repos

    def _package_info_from_package_record(self, record: PackageRecord) -> PackageInfo:
        if record.get("noarch", None) and record.noarch.value in ("python", "generic"):
            noarch = NoArchType(record.noarch.value.title())
        else:
            noarch = NoArchType("No")
        # include the python_site_packages_path attribute if libmambapy includes support
        if _SUPPORTS_PYTHON_SITE_PACKAGES:
            extra = {
                "python_site_packages_path": record.get("python_site_packages_path") or "",
            }
        else:
            extra = {}

        timestamp_ms = record.get("timestamp") or 0
        if timestamp_ms < MAX_SECONDS_TIMESTAMP:
            timestamp_ms *= 1000

        return PackageInfo(
            name=record.name,
            version=record.version,
            build_string=record.build or "",
            build_number=record.build_number or 0,
            channel=str(record.channel),
            package_url=record.get("url") or "",
            platform=record.subdir,
            filename=record.fn or f"{record.name}-{record.version}-{record.build or ''}",
            license=record.get("license") or "",
            md5=record.get("md5") or "",
            sha256=record.get("sha256") or "",
            # conda can have list or tuple, but libmamba only accepts lists
            track_features=list(record.get("track_features") or []),
            depends=list(record.get("depends") or []),
            constrains=list(record.get("constrains") or []),
            defaulted_keys=list(record.get("defaulted_keys") or []),
            noarch=noarch,
            size=record.get("size") or 0,
            timestamp=int(timestamp_ms),
            **extra,
        )

    def _set_repo_priorities(self) -> None:
        has_priority = context.channel_priority in (
            ChannelPriority.STRICT,
            ChannelPriority.FLEXIBLE,
        )

        subprio_index = len(self.repos)
        if has_priority:
            # max channel priority value is the number of unique channels
            channel_prio = len({repo.canonical_name for repo in self.repos})
            current_channel_name = self.repos[0].canonical_name

        for repo_info in self.repos:
            if repo_info.repo is None:
                continue
            if has_priority:
                if repo_info.canonical_name != current_channel_name:
                    channel_prio -= 1
                    current_channel_name = repo_info.canonical_name
                priority = channel_prio
            else:
                priority = 0
            if has_priority:
                # NOTE: -- This was originally 0, but we need 1.
                # Otherwise, conda/conda @ test_create::test_force_remove fails :shrug:
                subpriority = 1
            else:
                subpriority = subprio_index
                subprio_index -= 1

            log.debug(
                "Channel: %s, prio: %s : %s",
                repo_info.url_no_cred,
                priority,
                subpriority,
            )
            self.db.set_repo_priority(repo_info.repo, Priorities(priority, subpriority))

    # region Repoquery
    #################

    def search(
        self,
        queries: Iterable[str | MatchSpec] | str | MatchSpec,
        return_type: Literal["records", "dict", "raw"] = "records",
    ) -> list[PackageRecord] | dict[str, Any] | QueryResult:
        if isinstance(queries, (str, MatchSpec)):
            queries = [queries]
        queries = list(map(str, queries))
        result = Query.find(self.db, queries)
        return self._process_query_result(result, return_type)

    def depends(
        self,
        query: str | MatchSpec,
        tree: bool = False,
        return_type: Literal["records", "dict", "raw"] = "records",
    ) -> list[PackageRecord] | dict[str, Any] | QueryResult:
        query = str(query)
        result = Query.depends(self.db, query, tree)
        return self._process_query_result(result, return_type)

    def whoneeds(
        self,
        query: str | MatchSpec,
        tree: bool = False,
        return_type: Literal["records", "dict", "raw"] = "records",
    ) -> list[PackageRecord] | dict[str, Any] | QueryResult:
        query = str(query)
        result = Query.whoneeds(self.db, query, tree)
        return self._process_query_result(result, return_type)

    def explicit_pool(self, specs: Iterable[MatchSpec]) -> tuple[str, ...]:
        """
        Returns all the package names that (might) depend on the passed specs
        """
        explicit_pool: set[str] = set()
        for spec in specs:
            pkg_records = self.depends(spec.dist_str())
            for record in pkg_records:
                explicit_pool.add(record.name)
        return tuple(explicit_pool)

    def _process_query_result(
        self,
        result: QueryResult,
        return_type: Literal["records", "dict", "raw"] = "records",
    ) -> list[PackageRecord] | dict[str, Any] | QueryResult:
        if return_type == "raw":
            return result
        result = result.to_dict()
        if result.get("result", {}).get("status") != "OK":
            query_type = result.get("query", {}).get("type", "<Unknown>")
            query = result.get("query", {}).get("query", "<Unknown>")
            error_msg = result.get("result", {}).get("msg", f"Faulty response: {result.json()}")
            raise ValueError(f"{query_type} query '{query}' failed: {error_msg}")
        if return_type == "records":
            pkg_records = []
            for pkg in result["result"]["pkgs"]:
                record = PackageRecord(**pkg)
                pkg_records.append(record)
            return pkg_records
        # return_type == "dict"
        return result

    # endregion
