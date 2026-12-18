# Copyright (C) 2022 Anaconda, Inc
# Copyright (C) 2023 conda
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from conda.base.context import reset_context
from conda.common.compat import on_win
from conda.core.exclude_newer import ExcludeNewerPolicy, _ChannelCutoff
from conda.core.subdir_data import SubdirData
from conda.exceptions import UnavailableInvalidChannel
from conda.gateways.logging import initialize_logging
from conda.models.channel import Channel
from conda.models.records import PackageRecord

from conda_libmamba_solver.index import (
    LibMambaIndexHelper,
    _package_info_from_package_dict,
)

if TYPE_CHECKING:
    import os

    from conda.testing.fixtures import HttpTestServerFixture
    from pytest_mock import MockerFixture


initialize_logging()
DATA = Path(__file__).parent / "data"
NOW = 1_700_000_000.0
DAY = 86400


def test_given_channels(monkeypatch: pytest.MonkeyPatch, tmp_path: os.PathLike):
    monkeypatch.setenv("CONDA_PKGS_DIRS", str(tmp_path))
    reset_context()
    libmamba_index = LibMambaIndexHelper.from_platform_aware_channel(
        channel=Channel("conda-test/noarch")
    )
    assert libmamba_index.db.repo_count() == 1

    conda_index = SubdirData(Channel("conda-test/noarch"))
    conda_index.load()

    assert libmamba_index.db.package_count() == len(tuple(conda_index.iter_records()))


@pytest.mark.parametrize(
    "only_tar_bz2",
    (
        pytest.param("1", id="CONDA_USE_ONLY_TAR_BZ2=true"),
        pytest.param("", id="CONDA_USE_ONLY_TAR_BZ2=false"),
    ),
)
def test_defaults_use_only_tar_bz2(monkeypatch: pytest.MonkeyPatch, only_tar_bz2: bool):
    """
    Defaults is particular in the sense that it offers both .tar.bz2 and .conda for LOTS
    of packages. SubdirData ignores .tar.bz2 entries if they have a .conda counterpart.
    So if we count all the packages in each implementation, libmamba's has way more.
    To remain accurate, we test this with `use_only_tar_bz2`:
        - When true, we only count .tar.bz2
        - When false, we only count .conda
    """
    monkeypatch.setenv("CONDA_USE_ONLY_TAR_BZ2", only_tar_bz2)
    reset_context()
    libmamba_index = LibMambaIndexHelper(
        channels=[Channel("defaults")],
        subdirs=("noarch",),
        installed_records=(),  # do not load installed
        pkgs_dirs=(),  # do not load local cache as a channel
    )
    n_repos = 3 if on_win else 2
    assert len(libmamba_index.repos) == n_repos

    libmamba_dot_conda_total = libmamba_index.n_packages(
        filter_=lambda pkg: pkg.package_url.endswith(".conda")
    )
    libmamba_tar_bz2_total = libmamba_index.n_packages(
        filter_=lambda pkg: pkg.package_url.endswith(".tar.bz2")
    )

    conda_dot_conda_total = 0
    conda_tar_bz2_total = 0
    for channel_url in Channel("defaults/noarch").urls(subdirs=("noarch",)):
        conda_index = SubdirData(Channel(channel_url))
        conda_index.load()
        for pkg in conda_index.iter_records():
            if pkg["url"].endswith(".conda"):
                conda_dot_conda_total += 1
            elif pkg["url"].endswith(".tar.bz2"):
                conda_tar_bz2_total += 1
            else:
                raise RuntimeError(f"Unrecognized package URL: {pkg['url']}")

    if only_tar_bz2:
        assert conda_tar_bz2_total == libmamba_tar_bz2_total
        assert libmamba_dot_conda_total == conda_dot_conda_total == 0
    else:
        assert conda_dot_conda_total == libmamba_dot_conda_total
        assert conda_tar_bz2_total == libmamba_tar_bz2_total


def test_reload_channels(tmp_path: Path):
    (tmp_path / "noarch").mkdir(parents=True, exist_ok=True)
    shutil.copy(DATA / "mamba_repo" / "noarch" / "repodata.json", tmp_path / "noarch")
    initial_repodata = (tmp_path / "noarch" / "repodata.json").read_text()
    index = LibMambaIndexHelper(channels=[Channel(str(tmp_path))])
    initial_count = index.n_packages()
    SubdirData._cache_.clear()

    data = json.loads(initial_repodata)
    package = data["packages"]["test-package-0.1-0.tar.bz2"]
    data["packages"]["test-package-copy-0.1-0.tar.bz2"] = {**package, "name": "test-package-copy"}
    modified_repodata = json.dumps(data)
    (tmp_path / "noarch" / "repodata.json").write_text(modified_repodata)

    assert initial_repodata != modified_repodata
    # TODO: Remove this sleep after addressing
    # https://github.com/conda/conda/issues/13783
    time.sleep(1)
    index.reload_channel(Channel(str(tmp_path)))
    assert index.n_packages() == initial_count + 1


@pytest.mark.parametrize(
    "repodata_fn", ("current_repodata.json", "custom_repodata.json", "repodata.json")
)
@pytest.mark.parametrize(
    "subdirs",
    (
        pytest.param(("noarch",), id="noarch"),
        pytest.param(("win-arm64", "noarch"), id="missing-platform"),
    ),
)
def test_missing_repodata_falls_back(
    http_test_server: HttpTestServerFixture,
    repodata_fn: str,
    subdirs: tuple[str, ...],
):
    noarch = http_test_server.directory / "noarch"
    noarch.mkdir()
    shutil.copy(DATA / "mamba_repo" / "noarch" / "repodata.json", noarch)

    index = LibMambaIndexHelper(
        channels=[Channel(http_test_server.url)],
        subdirs=subdirs,
        repodata_fn=repodata_fn,
    )

    assert [
        (record.name, record.version, record.subdir) for record in index.search("test-package")
    ] == [("test-package", "0.1", "noarch")]


@pytest.mark.parametrize("repodata_fn", ("current_repodata.json", "repodata.json"))
def test_missing_noarch_repodata(
    http_test_server: HttpTestServerFixture,
    repodata_fn: str,
):
    with pytest.raises(UnavailableInvalidChannel):
        LibMambaIndexHelper(
            channels=[Channel(http_test_server.url)],
            subdirs=("noarch",),
            repodata_fn=repodata_fn,
        )


def test_available_alternate_repodata(http_test_server: HttpTestServerFixture):
    noarch = http_test_server.directory / "noarch"
    noarch.mkdir()
    shutil.copy(DATA / "mamba_repo" / "noarch" / "repodata.json", noarch)
    (noarch / "current_repodata.json").write_text('{"packages": {}}')

    index = LibMambaIndexHelper(
        channels=[Channel(http_test_server.url)],
        subdirs=("noarch",),
        repodata_fn="current_repodata.json",
    )

    assert index.n_packages() == 0


def test_index_installed_records():
    record = PackageRecord(
        name="example",
        version="1.0",
        build="py_0",
        build_number=0,
        subdir="noarch",
        noarch="python",
        depends=["python >=3.10"],
        url="https://example.invalid/channel/noarch/example-1.0-py_0.conda",
        sha256="a" * 64,
    )

    index = LibMambaIndexHelper(channels=(), installed_records=(record,), pkgs_dirs=())

    (package,) = index.db.packages_in_repo(index.repos[0].repo)
    assert package.name == record.name
    assert package.version == record.version
    assert package.build_string == record.build
    assert package.dependencies == list(record.depends)
    assert package.package_url == record.url
    assert package.sha256 == record.sha256


def test_package_info_from_package_dict_add_pip_as_python_dependency():
    """
    Test that _package_info_from_package_dict appends "pip" to dependencies
    when add_pip_as_python_dependency=True for Python packages.
    """
    # Test with Python 3.x package and add_pip_as_python_dependency=True
    python_record = {
        "name": "python",
        "version": "3.11.0",
        "build": "h96f0305_0",
        "build_number": 0,
        "depends": ["libffi >=3.4,<4.0"],
        "subdir": "osx-64",
    }

    package_info = _package_info_from_package_dict(
        python_record,
        "python-3.11.0-h96f0305_0.tar.bz2",
        url="https://conda.anaconda.com/pkgs/main/osx-64/python-3.11.0-h96f0305_0.tar.bz2",
        channel_id="pkgs/main",
        add_pip_as_python_dependency=True,
    )

    # pip should be appended to dependencies
    assert "pip" in package_info.dependencies
    assert "libffi >=3.4,<4.0" in package_info.dependencies
    assert len(package_info.dependencies) == 2
    assert package_info.name == "python"
    assert package_info.version == "3.11.0"


def test_package_info_from_package_dict_add_pip_as_python_dependency_false():
    """
    Test that _package_info_from_package_dict does NOT append "pip" when
    add_pip_as_python_dependency=False.
    """
    python_record = {
        "name": "python",
        "version": "3.11.0",
        "build": "h96f0305_0",
        "build_number": 0,
        "depends": ["libffi >=3.4,<4.0"],
        "subdir": "osx-64",
    }

    package_info = _package_info_from_package_dict(
        python_record,
        "python-3.11.0-h96f0305_0.tar.bz2",
        url="https://conda.anaconda.com/pkgs/main/osx-64/python-3.11.0-h96f0305_0.tar.bz2",
        channel_id="pkgs/main",
        add_pip_as_python_dependency=False,
    )

    # pip should NOT be appended
    assert "pip" not in package_info.dependencies
    assert len(package_info.dependencies) == 1
    assert list(package_info.dependencies) == ["libffi >=3.4,<4.0"]


def test_package_info_from_package_dict_add_pip_python2():
    """
    Test that _package_info_from_package_dict appends "pip" for Python 2.x packages.
    """
    python_record = {
        "name": "python",
        "version": "2.7.18",
        "build": "h9ed2024_0",
        "build_number": 0,
        "depends": [],
        "subdir": "osx-64",
    }

    package_info = _package_info_from_package_dict(
        python_record,
        "python-2.7.18-h9ed2024_0.tar.bz2",
        url="https://conda.anaconda.com/pkgs/main/osx-64/python-2.7.18-h9ed2024_0.tar.bz2",
        channel_id="pkgs/main",
        add_pip_as_python_dependency=True,
    )

    # pip should be appended for Python 2.x as well
    assert "pip" in package_info.dependencies
    assert len(package_info.dependencies) == 1


def test_package_info_from_package_dict_add_pip_non_python_package():
    """
    Test that _package_info_from_package_dict does NOT append "pip" for non-Python packages.
    """
    record = {
        "name": "numpy",
        "version": "1.24.0",
        "build": "py311h5a7a992_0",
        "build_number": 0,
        "depends": ["python >=3.11"],
        "subdir": "osx-64",
    }

    package_info = _package_info_from_package_dict(
        record,
        "numpy-1.24.0-py311h5a7a992_0.tar.bz2",
        url="https://conda.anaconda.com/pkgs/main/osx-64/numpy-1.24.0-py311h5a7a992_0.tar.bz2",
        channel_id="pkgs/main",
        add_pip_as_python_dependency=True,
    )

    # pip should NOT be appended for non-Python packages
    assert "pip" not in package_info.dependencies
    assert len(package_info.dependencies) == 1
    assert list(package_info.dependencies) == ["python >=3.11"]


def test_package_info_from_package_dict_add_pip_invalid_version():
    """
    Test that _package_info_from_package_dict does NOT append "pip" for Python packages
    with versions that don't start with "2." or "3.".
    """
    record = {
        "name": "python",
        "version": "1.0.0",  # Invalid Python version
        "build": "h0000_0",
        "build_number": 0,
        "depends": [],
        "subdir": "osx-64",
    }

    package_info = _package_info_from_package_dict(
        record,
        "python-1.0.0-h0000_0.tar.bz2",
        url="https://conda.anaconda.com/pkgs/main/osx-64/python-1.0.0-h0000_0.tar.bz2",
        channel_id="pkgs/main",
        add_pip_as_python_dependency=True,
    )

    # pip should NOT be appended for invalid Python versions
    assert "pip" not in package_info.dependencies
    assert len(package_info.dependencies) == 0


def test_exclude_newer_timestamp_unset():
    index = object.__new__(LibMambaIndexHelper)
    index.exclude_newer_policy = ExcludeNewerPolicy()

    assert index._exclude_newer_timestamp is None


def test_exclude_newer_timestamp_uses_libmambapy_2_9():
    index = object.__new__(LibMambaIndexHelper)
    index.channels = []
    index.subdirs = ("noarch",)
    index.exclude_newer_policy = ExcludeNewerPolicy(global_cutoff=1234.56)

    assert index._exclude_newer_timestamp == 1234
    index._init_db()


def test_exclude_newer_timestamp_falls_back_before_libmambapy_2_9(
    mocker: MockerFixture,
):
    index = object.__new__(LibMambaIndexHelper)
    index.exclude_newer_policy = ExcludeNewerPolicy(global_cutoff=1234.56)
    mocker.patch("conda_libmamba_solver.index.mamba_version", return_value="2.8.1")

    assert index._exclude_newer_timestamp is None


def test_exclude_newer_timestamp_is_disabled_for_policy_overrides():
    index = object.__new__(LibMambaIndexHelper)
    index.exclude_newer_policy = ExcludeNewerPolicy.from_values(
        "1d",
        {"openssl": False},
        channel_settings=({"channel": "https://example.test/conda", "exclude_newer": "3d"},),
        now=NOW,
    )

    assert index._exclude_newer_timestamp is None


def test_native_exclude_newer_skips_solv_cache(
    mocker: MockerFixture,
    tmp_path: Path,
):
    index = object.__new__(LibMambaIndexHelper)
    index.exclude_newer_policy = ExcludeNewerPolicy(global_cutoff=1234)
    index._use_python_exclude_newer_filter = False
    index.db = mocker.Mock()
    index.db.add_repo_from_repodata_json.return_value = mocker.sentinel.repo
    mocker.patch("conda_libmamba_solver.index.mamba_version", return_value="2.9.0")

    repo = index._load_repo_info_from_json_path(
        tmp_path / "repodata.json",
        "https://example.test/conda/noarch",
        mocker.Mock(etag="etag", mod="mod"),
    )

    assert repo is mocker.sentinel.repo
    index.db.add_repo_from_native_serialization.assert_not_called()
    index.db.native_serialize_repo.assert_not_called()


def test_native_exclude_newer_keeps_installed_records(mocker: MockerFixture):
    index = object.__new__(LibMambaIndexHelper)
    index.exclude_newer_policy = ExcludeNewerPolicy(global_cutoff=1234)
    index.db = mocker.Mock()
    package = mocker.Mock(timestamp=5678)
    mocker.patch.object(index, "_package_info_from_package_record", return_value=package)
    mocker.patch("conda_libmamba_solver.index.mamba_version", return_value="2.9.0")

    index._load_installed((mocker.sentinel.record,))

    assert package.timestamp == 0


def test_native_exclude_newer_uses_indexed_timestamp_for_shards(mocker: MockerFixture):
    index = object.__new__(LibMambaIndexHelper)
    index.exclude_newer_policy = ExcludeNewerPolicy(global_cutoff=1234)
    index.subdirs = ("noarch",)
    index._add_pip_as_python_dependency = False
    index.db = mocker.Mock()
    package = mocker.Mock(timestamp=5678)
    mocker.patch(
        "conda_libmamba_solver.index._package_info_from_package_dict",
        return_value=package,
    )
    mocker.patch("conda_libmamba_solver.index.mamba_version", return_value="2.9.0")
    shard = mocker.Mock(base_url="https://example.test/conda/noarch/")
    shard.iter_records.return_value = (
        (
            "package-1.0-0.conda",
            {"name": "package", "indexed_timestamp": 1000, "timestamp": 5678},
        ),
    )

    index._load_repo_info_from_repodata_dict({"https://example.test/conda/noarch": shard})

    assert package.timestamp == 0


def test_native_exclude_newer_keeps_shard_timestamps_within_cutoff(mocker: MockerFixture):
    # libmamba breaks ties between equal builds by timestamp, and conda copies the
    # solver's timestamp into repodata_record.json, so only clear it where needed.
    mocker.patch("conda_libmamba_solver.index.mamba_version", return_value="2.9.0")
    index = _exclude_newer_index(mocker, ExcludeNewerPolicy(global_cutoff=NOW - DAY))
    records = {
        "built-1.0-0.conda": _exclude_newer_record("built", 2 * DAY),
        "indexed-1.0-0.conda": _exclude_newer_record(
            "indexed", 60, indexed_timestamp=int((NOW - 2 * DAY) * 1000)
        ),
    }

    _load_shard(mocker, index, "https://example.test/conda/noarch", records)

    packages = index.db.add_repo_from_packages.call_args.kwargs["packages"]
    timestamps = {package.name: package.timestamp for package in packages}
    assert timestamps == {"built": int((NOW - 2 * DAY) * 1000), "indexed": 0}


def test_exclude_newer_record_filter_honors_package_and_channel_overrides():
    index = object.__new__(LibMambaIndexHelper)
    index.exclude_newer_policy = ExcludeNewerPolicy.from_values(
        "1d",
        {"openssl": "false", "numpy": "1d"},
        channel_settings=({"channel": "https://example.test/conda", "exclude_newer": "3d"},),
        now=NOW,
    )

    def allowed(name: str, channel_url: str, timestamp: float) -> bool:
        filename = f"{name}-1.0-0.tar.bz2"
        package_url = f"{channel_url}/{filename}"
        return index._record_allowed(
            {"name": name, "timestamp": timestamp},
            filename,
            channel_url,
            package_url,
        )

    assert allowed("openssl", "https://example.test/conda/linux-64", NOW - 60)
    assert allowed("numpy", "https://example.test/conda/linux-64", NOW - 2 * DAY)
    assert not allowed("scipy", "https://example.test/conda/linux-64", NOW - 2 * DAY)
    assert allowed("scipy", "https://other.example.test/conda/linux-64", NOW - 2 * DAY)


def _exclude_newer_index(mocker: MockerFixture, policy: ExcludeNewerPolicy) -> LibMambaIndexHelper:
    index = object.__new__(LibMambaIndexHelper)
    index.exclude_newer_policy = policy
    index._add_pip_as_python_dependency = False
    index.db = mocker.Mock()
    return index


def _kept_filenames(index: LibMambaIndexHelper) -> set[str]:
    packages = index.db.add_repo_from_packages.call_args.kwargs["packages"]
    return {package.filename for package in packages}


def _exclude_newer_record(name: str, age: float = 60, **extra) -> dict:
    return {
        "name": name,
        "version": "1.0",
        "build": "0",
        "build_number": 0,
        "depends": [],
        "timestamp": int((NOW - age) * 1000),
        **extra,
    }


def _load_filtered_json(
    index: LibMambaIndexHelper,
    tmp_path: Path,
    channel_url: str,
    records: dict,
    info: dict | None = None,
) -> set[str]:
    json_path = tmp_path / "repodata.json"
    json_path.write_text(
        json.dumps({"info": info or {}, "packages": records, "packages.conda": {}})
    )
    index._load_repo_info_from_filtered_json_path(json_path, channel_url, "conda")
    return _kept_filenames(index)


def _load_shard(
    mocker: MockerFixture,
    index: LibMambaIndexHelper,
    channel_url: str,
    records: dict,
    base_url: str | None = None,
) -> set[str]:
    shard = mocker.Mock(base_url=base_url or f"{channel_url}/")
    shard.iter_records.return_value = tuple(records.items())
    index._load_repo_info_from_repodata_dict({channel_url: shard})
    return _kept_filenames(index)


@pytest.mark.parametrize(
    "base_url", ("https://files.example.test/pkgs/", "https://files.example.test/pkgs")
)
def test_exclude_newer_json_fallback_downloads_from_repodata_base_url(
    mocker: MockerFixture,
    tmp_path: Path,
    base_url: str,
):
    """Like libmamba, the Python fallback honors the CEP-15 ``info.base_url``."""
    index = _exclude_newer_index(mocker, ExcludeNewerPolicy.from_values("1d", {}, now=NOW))

    _load_filtered_json(
        index,
        tmp_path,
        "https://example.test/conda/linux-64",
        {"numpy-1.0-0.tar.bz2": _exclude_newer_record("numpy", 2 * DAY)},
        info={"base_url": base_url},
    )

    packages = index.db.add_repo_from_packages.call_args.kwargs["packages"]
    assert [package.package_url for package in packages] == [
        "https://files.example.test/pkgs/numpy-1.0-0.tar.bz2"
    ]


def test_exclude_newer_channel_selectors_match_repodata_base_url(
    mocker: MockerFixture,
    tmp_path: Path,
):
    policy = ExcludeNewerPolicy.from_values(
        "",
        {},
        channel_settings=({"channel": "https://files.example.test/pkgs", "exclude_newer": "1d"},),
        now=NOW,
    )
    index = _exclude_newer_index(mocker, policy)

    kept = _load_filtered_json(
        index,
        tmp_path,
        "https://example.test/conda/linux-64",
        {"numpy-1.0-0.tar.bz2": _exclude_newer_record("numpy")},
        info={"base_url": "https://files.example.test/pkgs/"},
    )

    assert kept == set()


@pytest.mark.parametrize(
    ("selector", "kept"),
    [
        ("https://example.test/conda/*/numpy-*", {"scipy", "remote"}),
        ("https://files.example.test/packages", {"numpy", "scipy"}),
        ("https://example.test/conda", set()),
    ],
    ids=("url-glob", "foreign-download-host", "channel"),
)
def test_exclude_newer_channel_selectors_match_package_urls(
    mocker: MockerFixture,
    tmp_path: Path,
    selector: str,
    kept: set[str],
):
    """URL globs and a package's own download URL select single packages."""
    records = {f"{name}-1.0-0.tar.bz2": _exclude_newer_record(name) for name in ("numpy", "scipy")}
    records["remote-1.0-0.tar.bz2"] = _exclude_newer_record(
        "remote", url="https://files.example.test/packages/remote-1.0-0.tar.bz2"
    )
    policy = ExcludeNewerPolicy.from_values(
        "", {}, channel_settings=({"channel": selector, "exclude_newer": "1d"},), now=NOW
    )
    index = _exclude_newer_index(mocker, policy)

    kept_filenames = _load_filtered_json(
        index, tmp_path, "https://example.test/conda/linux-64", records
    )

    assert kept_filenames == {f"{name}-1.0-0.tar.bz2" for name in kept}


def test_exclude_newer_per_file_cutoff_keeps_per_record_results(
    mocker: MockerFixture,
    tmp_path: Path,
):
    channel_url = "https://example.test/conda/linux-64"
    records = {
        f"{name}-{days}-0.tar.bz2": _exclude_newer_record(name, days * DAY)
        for name in ("numpy", "openssl", "scipy")
        for days in (0, 2, 5, 10)
    }
    records["indexed-1.0-0.tar.bz2"] = _exclude_newer_record(
        "indexed", indexed_timestamp=int((NOW - 10 * DAY) * 1000)
    )
    records["untimed-1.0-0.tar.bz2"] = {
        key: value for key, value in _exclude_newer_record("untimed").items() if key != "timestamp"
    }
    records["remote-1.0-0.tar.bz2"] = _exclude_newer_record(
        "remote", url="https://files.example.test/packages/remote-1.0-0.tar.bz2"
    )
    policy = ExcludeNewerPolicy.from_values(
        "1d",
        {"openssl": False, "numpy": "3d"},
        channel_settings=(
            {"channel": "https://example.test/conda", "exclude_newer": "7d"},
            {"channel": "https://files.example.test/packages", "exclude_newer": False},
        ),
        now=NOW,
    )
    expected = {
        filename
        for filename, record in records.items()
        if policy.should_include(
            {
                **record,
                "channel": channel_url,
                "fn": filename,
                "url": record.get("url") or f"{channel_url}/{filename}",
            }
        )
    }
    assert set() < expected < set(records)
    index = _exclude_newer_index(mocker, policy)

    assert _load_filtered_json(index, tmp_path, channel_url, records) == expected


@pytest.mark.parametrize("loader", ("json", "shard"))
def test_exclude_newer_matches_plain_channel_selector_once_per_file(
    mocker: MockerFixture,
    tmp_path: Path,
    loader: str,
):
    channel_url = "https://example.test/conda/linux-64"
    records = {
        f"{name}-1.0-0.tar.bz2": _exclude_newer_record(name) for name in ("numpy", "scipy", "zlib")
    }
    policy = ExcludeNewerPolicy.from_values(
        "",
        {},
        channel_settings=({"channel": "https://example.test/conda", "exclude_newer": "1d"},),
        now=NOW,
    )
    index = _exclude_newer_index(mocker, policy)
    matches = mocker.spy(_ChannelCutoff, "matches")

    if loader == "json":
        kept = _load_filtered_json(index, tmp_path, channel_url, records)
    else:
        kept = _load_shard(mocker, index, channel_url, records)

    assert kept == set()
    assert matches.call_count == 1


@pytest.mark.parametrize(
    ("selector", "kept"),
    [
        ("https://files.example.test/packages", set()),
        ("https://elsewhere.example.test/pkgs", {"numpy", "remote"}),
    ],
    ids=("package-base-url", "record-url"),
)
def test_exclude_newer_shard_selectors_match_download_location(
    mocker: MockerFixture,
    selector: str,
    kept: set[str],
):
    """Shard records download from the shard base URL, not their own ``url``."""
    records = {
        "numpy-1.0-0.tar.bz2": _exclude_newer_record("numpy"),
        "remote-1.0-0.tar.bz2": _exclude_newer_record(
            "remote", url="https://elsewhere.example.test/pkgs/remote-1.0-0.tar.bz2"
        ),
    }
    policy = ExcludeNewerPolicy.from_values(
        "", {}, channel_settings=({"channel": selector, "exclude_newer": "1d"},), now=NOW
    )
    index = _exclude_newer_index(mocker, policy)

    kept_filenames = _load_shard(
        mocker,
        index,
        "https://example.test/conda/linux-64",
        records,
        base_url="https://files.example.test/packages/linux-64/",
    )

    assert kept_filenames == {f"{name}-1.0-0.tar.bz2" for name in kept}
