# Copyright (C) 2022 Anaconda, Inc
# Copyright (C) 2023 conda
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from subprocess import check_call
from typing import TYPE_CHECKING
from urllib.request import urlretrieve

import pytest
from conda.base.context import context
from conda.common.compat import on_linux, on_win
from conda.core.prefix_data import PrefixData
from conda.exceptions import DryRunExit
from conda.models.channel import Channel
from conda.testing.integration import package_is_installed

from conda_libmamba_solver.index import LibMambaIndexHelper

from .http_channel_helpers import MAMBA_REPO, TOKEN, basic_auth_url
from .utils import conda_subprocess, write_env_config

if TYPE_CHECKING:
    from conda.testing.fixtures import (
        CondaCLIFixture,
        HttpTestServerFixture,
        PathFactoryFixture,
        TmpEnvFixture,
    )
    from pytest_mock import MockerFixture


DATA = Path(__file__).parent / "data"


def test_channel_matchspec(conda_cli: CondaCLIFixture, path_factory: PathFactoryFixture) -> None:
    stdout, _, _ = conda_cli(
        "create",
        f"--prefix={path_factory()}",
        "--solver=libmamba",
        "--json",
        "--override-channels",
        "--channel=defaults",
        "conda-forge::libblas=*=*openblas",
        "python=3.14" if context.subdir == "win-arm64" else "python=3.9",
    )
    result = json.loads(stdout)
    assert result["success"] is True
    for record in result["actions"]["LINK"]:
        if record["name"] == "numpy":
            assert record["channel"] == "conda-forge"
        elif record["name"] == "python":
            assert record["channel"] == "pkgs/main"


def test_channels_prefixdata(tmp_env: TmpEnvFixture) -> None:
    """
    Make sure libmamba does not complain about missing channels
    used in previous commands.

    See https://github.com/conda/conda/issues/11790
    """
    python = "python=3.14" if context.subdir == "win-arm64" else "python=3.13"
    with tmp_env("conda-forge::xz", python, "--solver=libmamba") as prefix:
        p = conda_subprocess(
            "install",
            "-yp",
            prefix,
            "pytest",
            "--solver=libmamba",
        )
        assert (
            "Selected channel specific (or force-reinstall) job, "
            "but package is not available from channel. "
            "Solve job will fail." not in (p.stdout + p.stderr)
        )


def test_channels_installed_unavailable(
    tmp_env: TmpEnvFixture,
    conda_cli: CondaCLIFixture,
) -> None:
    """Ensure we don't fail if a channel coming ONLY from an installed pkg is unavailable"""
    with tmp_env("xz", "--solver=libmamba") as prefix:
        pd = PrefixData(prefix)
        pd.load()
        record = pd.get("xz")
        assert record
        record.channel = Channel.from_url("file:///nonexistent")

        _, _, retcode = conda_cli(
            "install",
            f"--prefix={prefix}",
            "zlib",
            "--solver=libmamba",
            "--dry-run",
            raises=DryRunExit,
        )


def _setup_conda_forge_as_defaults(prefix, force=False):
    write_env_config(
        prefix,
        force=force,
        channels=["defaults"],
        default_channels=["conda-forge"],
    )


@pytest.mark.parametrize("http_test_server", [MAMBA_REPO], indirect=True)
def test_installed_channel_is_not_fetched(
    http_test_server: HttpTestServerFixture,
    mocker: MockerFixture,
    path_factory: PathFactoryFixture,
) -> None:
    """Do not fetch channels found only in installed-prefix metadata.

    See https://github.com/conda/conda-libmamba-solver/issues/108.
    """
    channel = MAMBA_REPO.resolve().as_uri()
    prefix = path_factory()
    env = os.environ.copy()
    env["CONDA_PKGS_DIRS"] = str(path_factory())

    conda_subprocess(
        "create",
        f"--prefix={prefix}",
        "--override-channels",
        f"--channel={channel}",
        "--solver=libmamba",
        "--yes",
        "test-package",
        env=env,
    )
    meta_files = list(Path(prefix).glob("conda-meta/test-package-*.json"))
    assert len(meta_files) == 1, meta_files
    record = json.loads(meta_files[0].read_text())
    foreign_subdir = http_test_server.get_url("noarch")
    record["channel"] = foreign_subdir
    record["base_url"] = http_test_server.url
    record["url"] = http_test_server.get_url(f"noarch/{record['fn']}")
    meta_files[0].write_text(json.dumps(record))

    write_env_config(prefix, channels=[channel])
    env["CONDA_PREFIX"] = str(prefix)
    env["CONDARC"] = str(prefix / ".condarc")
    # The foreign channel is available, but a later solve must never contact it.
    requests = mocker.spy(http_test_server.server, "finish_request")

    # The historical implementation skipped channel injection with --override-channels.
    process = conda_subprocess(
        "install",
        f"--prefix={prefix}",
        "--solver=libmamba",
        "--dry-run",
        "--force-reinstall",
        "--json",
        "test-package",
        env=env,
    )
    result = json.loads(process.stdout)
    assert result["success"] is True, result
    assert [package["name"] for package in result["actions"]["LINK"]] == ["test-package"]
    assert requests.call_count == 0, requests.call_args_list


@pytest.mark.skipif(not on_linux, reason="Only run on Linux")
def test_jax_and_jaxlib():
    "https://github.com/conda/conda-libmamba-solver/issues/221"
    env = os.environ.copy()
    env["CONDA_SUBDIR"] = "linux-64"
    for specs in (("jax", "jaxlib"), ("jaxlib", "jax")):
        process = conda_subprocess(
            "create",
            "--name=unused",
            "--solver=libmamba",
            "--json",
            "--dry-run",
            "--override-channels",
            "-c",
            "defaults",
            f"conda-forge::{specs[0]}",
            f"conda-forge::{specs[1]}",
            explain=True,
            env=env,
        )
        result = json.loads(process.stdout)
        assert result["success"] is True
        pkgs = {pkg["name"] for pkg in result["actions"]["LINK"]}
        assert specs[0] in pkgs
        assert specs[1] in pkgs


def test_encoding_file_paths(tmp_path: Path):
    tmp_channel = tmp_path / "channel+some+encodable+bits"
    repo = Path(__file__).parent / "data/mamba_repo"
    shutil.copytree(repo, tmp_channel)
    process = conda_subprocess(
        "create",
        "-p",
        tmp_path / "env",
        "-c",
        tmp_channel,
        "test-package",
        "--solver=libmamba",
    )
    assert process.returncode == 0, process.stderr
    assert list((tmp_path / "env" / "conda-meta").glob("test-package-*.json"))


def test_conda_build_with_aliased_channels(tmp_path: Path) -> None:
    "https://github.com/conda/conda-libmamba-solver/issues/363"
    env = os.environ.copy()
    env["HOME"] = str(tmp_path)
    if on_win:
        env["CONDA_BLD_PATH"] = str(Path(os.environ.get("RUNNER_TEMP", tmp_path), "bld"))
    else:
        env["CONDA_BLD_PATH"] = str(tmp_path / "conda-bld")
    _setup_conda_forge_as_defaults(tmp_path, force=True)
    conda_subprocess(
        "build",
        DATA / "conda_build_recipes" / "jedi",
        "--override-channels",
        "--channel=defaults",
        capture_output=False,
        env=env,
    )


@pytest.mark.parametrize(
    "get_channel",
    [
        pytest.param(
            lambda s: s.url,
            id="none",
        ),
        pytest.param(
            lambda s: basic_auth_url(s, "user", "test"),
            id="basic",
        ),
        pytest.param(
            lambda s: basic_auth_url(s, "user@email.com", "test"),
            id="basic-email",
        ),
        pytest.param(
            lambda s: basic_auth_url(s, "user", "pass%23word"),
            id="basic-hash",
        ),
        pytest.param(
            lambda s: basic_auth_url(s, "user", "pass%3Fword"),
            id="basic-query",
        ),
        pytest.param(
            lambda s: basic_auth_url(s, "user", "pass%2Fword"),
            id="basic-slash",
        ),
        pytest.param(
            lambda s: f"{s.url}/t/{TOKEN}",
            id="token",
        ),
    ],
)
@pytest.mark.usefixtures("tmp_pkgs_dir")
def test_http_server_auth(
    mamba_repo_server: HttpTestServerFixture,
    conda_cli: CondaCLIFixture,
    path_factory: PathFactoryFixture,
    get_channel,
) -> None:
    channel = get_channel(mamba_repo_server)
    prefix = path_factory()
    _, stderr, returncode = conda_cli(
        "create",
        f"--prefix={prefix}",
        "--solver=libmamba",
        "--json",
        "--yes",
        "--override-channels",
        f"--channel={channel}",
        "test-package",
    )
    assert returncode == 0, stderr
    assert package_is_installed(prefix, "test-package")


def test_http_server_auth_token_in_defaults(
    mamba_repo_server: HttpTestServerFixture,
    path_factory: PathFactoryFixture,
    tmp_path: Path,
) -> None:
    # Run in a subprocess with an isolated condarc so the localhost token URL only
    # ever lives in `default_channels` for this process. conda caches the
    # resolved `defaults` multichannel process-wide (via MatchSpec ->
    # Channel.from_value), and that object survives reset_context/fresh_context,
    # so an in-process run would leak the dead server URL into later tests.
    channel = f"{mamba_repo_server.url}/t/{TOKEN}"
    condarc = tmp_path / ".condarc"
    env = os.environ.copy()
    env["HOME"] = str(tmp_path)
    env["CONDARC"] = str(condarc)
    if on_win:
        env["USERPROFILE"] = str(tmp_path)
    write_env_config(
        tmp_path,
        force=True,
        channels=["defaults"],
        default_channels=[channel],
    )
    process = conda_subprocess(
        "create",
        f"--prefix={path_factory()}",
        "--solver=libmamba",
        "--dry-run",
        "test-package",
        env=env,
    )
    assert process.returncode == 0, process.stderr


def test_local_spec() -> None:
    """https://github.com/conda/conda-libmamba-solver/issues/398"""
    env = os.environ.copy()
    env["CONDA_BLD_PATH"] = str(DATA / "mamba_repo")
    process = conda_subprocess(
        "create",
        "--dry-run",
        "--solver=libmamba",
        "--channel=local",
        "test-package",
        env=env,
    )
    assert process.returncode == 0, process.stderr

    process = conda_subprocess(
        "create",
        "--dry-run",
        "--solver=libmamba",
        "local::test-package",
        env=env,
    )
    assert process.returncode == 0, process.stderr


def test_nameless_channel(
    mamba_repo_server: HttpTestServerFixture,
    conda_cli: CondaCLIFixture,
    tmp_path: Path,
) -> None:
    out, err, rc = conda_cli(
        "create",
        f"--prefix={tmp_path}",
        "--solver=libmamba",
        "--yes",
        "--override-channels",
        f"--channel={mamba_repo_server.url}",
        "test-package",
    )
    assert not rc, err
    out, err, rc = conda_cli(
        "install",
        f"--prefix={tmp_path}",
        "--solver=libmamba",
        "--yes",
        f"--channel={mamba_repo_server.url}",
        "zlib",
    )
    assert not rc, err


def test_unknown_channels_do_not_crash(tmp_env: TmpEnvFixture, conda_cli: CondaCLIFixture) -> None:
    """https://github.com/conda/conda-libmamba-solver/issues/418"""
    DATA = Path(__file__).parent / "data"
    test_pkg = DATA / "mamba_repo" / "noarch" / "test-package-0.1-0.tar.bz2"
    with tmp_env("ca-certificates") as prefix:
        # copy pkg to a new non-channel-like location without repodata around to obtain
        # '<unknown>' channel and reproduce the issue
        temp_pkg = Path(prefix, "test-package-0.1-0.tar.bz2")
        shutil.copy(test_pkg, temp_pkg)
        conda_cli("install", f"--prefix={prefix}", "--yes", temp_pkg)
        assert package_is_installed(prefix, "test-package")
        conda_cli("install", f"--prefix={prefix}", "--yes", "zlib")
        assert package_is_installed(prefix, "zlib")


@pytest.mark.skipif(not on_linux, reason="Only run on Linux")
def test_use_cache_works_offline_fresh_install_keep(tmp_path):
    """
    https://github.com/conda/conda-libmamba-solver/issues/396

    constructor installers have a `-k` switch (keep) to leave the
    pkgs/ cache prepopulated. Offline updating from the cache should be a
    harmless no-op, not a hard crash.
    """
    miniforge_url = (
        "https://github.com/conda-forge/miniforge/releases/"
        f"latest/download/Miniforge3-Linux-{os.uname().machine}.sh"
    )
    urlretrieve(miniforge_url, tmp_path / "miniforge.sh")
    # bkfp: batch, keep, force, prefix
    check_call(["bash", str(tmp_path / "miniforge.sh"), "-bkfp", tmp_path / "miniforge"])
    env = os.environ.copy()
    env["CONDA_ROOT_PREFIX"] = str(tmp_path / "miniforge")
    env["CONDA_PKGS_DIRS"] = str(tmp_path / "miniforge" / "pkgs")
    env["CONDA_ENVS_DIRS"] = str(tmp_path / "miniforge" / "envs")
    env["HOME"] = str(tmp_path)  # ignore ~/.condarc
    args = (
        "update",
        "--solver=libmamba",
        "-p",
        tmp_path / "miniforge",
        "--all",
        "--dry-run",
        "--override-channels",
        "--channel=conda-forge",
    )
    kwargs = {"capture_output": False, "check": True, "env": env}
    conda_subprocess(*args, "--offline", **kwargs)
    conda_subprocess(*args, "--use-index-cache", **kwargs)
    conda_subprocess(*args, "--offline", "--use-index-cache", **kwargs)


def test_channels_are_percent_encoded(tmp_path):
    channel = tmp_path / "channel with spaces"
    noarch = channel / "noarch"
    noarch.mkdir(parents=True, exist_ok=True)
    (noarch / "repodata.json").write_text("{}")

    index = LibMambaIndexHelper(channels=[Channel(str(channel))])
    assert index.repos
    for repo in index.repos:
        assert "%20" in repo.url_no_cred
        assert "%20" in repo.url_w_cred

    index = LibMambaIndexHelper(channels=[], pkgs_dirs=[str(channel)])
    assert index.repos
    for repo in index.repos:
        assert "%20" in repo.url_no_cred
        assert "%20" in repo.url_w_cred
