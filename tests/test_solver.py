# Copyright (C) 2022 Anaconda, Inc
# Copyright (C) 2023 conda
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import json
import os
import re
import sys
from itertools import chain, permutations, repeat
from pathlib import Path
from subprocess import check_call, run
from textwrap import dedent
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from conda.base.constants import UpdateModifier
from conda.base.context import context, reset_context
from conda.common.compat import on_linux, on_mac, on_win
from conda.common.url import urlparse
from conda.core.index import Index
from conda.core.prefix_data import PrefixData
from conda.exceptions import (
    DryRunExit,
    PackagesNotFoundError,
    SpecsConfigurationConflictError,
    UnsatisfiableError,
)
from conda.models.channel import Channel
from conda.models.match_spec import MatchSpec
from conda.models.records import PackageRecord
from conda.testing.integration import package_is_installed
from conda_build.exceptions import DependencyNeedsBuildingError
from libmambapy.solver import Request
from libmambapy.specs import PackageInfo

from conda_libmamba_solver.exceptions import LibMambaUnsatisfiableError
from conda_libmamba_solver.solver import LibMambaSolver as Solver

from .utils import conda_subprocess, python_site_packages_path_support

if TYPE_CHECKING:
    from conda.testing.fixtures import CondaCLIFixture, TmpEnvFixture
    from pytest import MonkeyPatch
    from pytest_mock import MockerFixture


def test_conda_build_detection_preserves_lazy_index(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    solver = Solver(prefix=tmp_path / "env", channels=[])
    solver._index = Index(prepend=False, use_cache=False)
    monkeypatch.setattr(
        Index, "data", property(lambda self: pytest.fail("Index.data was accessed"))
    )

    def install_actions():
        return solver._called_from_conda_build()

    def get_install_actions():
        return install_actions()

    assert get_install_actions() is True
    assert solver._called_from_conda_build() is False

    solver._index = {}
    assert get_install_actions() is True

    solver._index = None
    assert get_install_actions() is False


@pytest.mark.parametrize("lazy", [True, False], ids=["lazy-index", "dict-index"])
def test_conda_build_channel_discovery_preserves_lazy_index(
    monkeypatch: MonkeyPatch, tmp_path: Path, lazy: bool
) -> None:
    first = (tmp_path / "first").as_uri()
    second = (tmp_path / "second").as_uri()
    index = Index(
        channels=[first, "https://example.invalid/channel", second],
        prepend=False,
        subdirs=("linux-64", "noarch"),
        use_cache=False,
    )
    if not lazy:
        records = [
            PackageRecord(
                name=f"package-{i}",
                version="1",
                build="0",
                build_number=0,
                channel=channel,
                subdir=channel.subdir,
            )
            for i, channel in enumerate(index.expanded_channels)
        ]
        index = {record: record for record in records}

    solver = Solver(prefix=tmp_path / "env", channels=[])
    solver._index = index
    monkeypatch.setattr(solver, "_called_from_conda_build", lambda: True)
    monkeypatch.setattr(
        Index, "data", property(lambda self: pytest.fail("Index.data was accessed"))
    )

    channels = solver._collect_channels_subdirs_from_conda_build()
    assert [channel.base_url for channel in channels] == [first, second]
    assert all(channel.platform is None for channel in channels)

    channels = solver._collect_channels_subdirs_from_conda_build(seen={Channel(first)})
    assert [channel.base_url for channel in channels] == [second]


@pytest.mark.usefixtures("historical_python_subdir")
def test_python_downgrade_reinstalls_noarch_packages(
    tmp_env: TmpEnvFixture,
    conda_cli: CondaCLIFixture,
) -> None:
    """
    Reported in https://github.com/conda/conda/issues/11346

    See also test_create::test_noarch_python_package_reinstall_on_pyver_change
    in conda/conda test suite. Note that we use conda-forge here deliberately;
    defaults at the time of writing (March 2022) packages pip as a non-noarch
    build, which means it has a different name across Python versions. conda-forge
    uses noarch here, so the package is the same across Python versions. Probably
    why upstream didn't catch this error before.
    """
    with tmp_env(
        "--override-channels",
        "--channel=conda-forge",
        "--solver=libmamba",
        "pip",
        "python=3.11",
    ) as prefix:
        assert PrefixData(prefix).get("python").version.startswith("3.11")
        if on_win:
            pip = str(prefix / "Scripts" / "pip.exe")
        else:
            pip = str(prefix / "bin" / "pip")
        check_call([pip, "--version"])

        conda_cli(
            "install",
            f"--prefix={prefix}",
            "--solver=libmamba",
            "--override-channels",
            "--channel=conda-forge",
            "--yes",
            "python=3.10",
            "pip",
        )
        PrefixData._cache_.clear()
        assert PrefixData(prefix).get("python").version.startswith("3.10")
        check_call([pip, "--version"])


def test_defaults_specs_work(conda_cli: CondaCLIFixture) -> None:
    """
    See https://github.com/conda/conda-libmamba-solver/issues/173

    `conda install defaults::<pkg_name>` fails with libmamba due to a
    mapping issue between conda and libmamba.Repo channel names.
    defaults is secretly (main, r and msys2), and repos are built using those
    actual channels. A bug in libmamba fails to map this relationship.

    We are testing our workaround (https://github.com/conda/conda-libmamba-solver/issues/173)
    works for now, but we should probably help fix this in libmamba.
    """
    out, err, rc = conda_cli(
        "create",
        "--dry-run",
        "--json",
        "--solver=libmamba",
        "--override-channels",
        "--channel=conda-forge",
        "python=3.14" if context.subdir == "win-arm64" else "python=3.10",
        "defaults::libarchive",
        raises=DryRunExit,
    )
    data = json.loads(out)
    assert data.get("success") is True
    for link in data["actions"]["LINK"]:
        if link["name"] == "libarchive":
            assert link["channel"] in ("defaults", "pkgs/main")
            break
    else:
        raise AssertionError("libarchive not found in LINK actions")


@pytest.mark.usefixtures("historical_python_subdir")
def test_determinism(tmpdir):
    "Based on https://github.com/conda/conda-libmamba-solver/issues/75"
    env = os.environ.copy()
    env.pop("PYTHONHASHSEED", None)
    env["CONDA_PKGS_DIRS"] = str(tmpdir / "pkgs")
    installed_bokeh_versions = []
    common_args = (
        sys.executable,
        "-mconda",
        "create",
        "--name=unused",
        "--dry-run",
        "--yes",
        "--json",
        "--solver=libmamba",
        "--channel=conda-forge",
        "--override-channels",
    )
    pkgs = ("python=3.8", "bokeh", "hvplot")
    # Two things being tested in the same loop:
    # - Repeated attempts of the same input should give the same result
    # - Input order (from the user side) should not matter, and should give the same result
    for i, pkg_list in enumerate(chain(repeat(pkgs, 10), permutations(pkgs, len(pkgs)))):
        offline = ("--offline",) if i else ()
        process = run([*common_args, *offline, *pkg_list], env=env, text=True, capture_output=True)
        if process.returncode:
            print("Attempt:", i)
            print(process.stdout)
            print(process.stderr, file=sys.stderr)
            process.check_returncode()
        data = json.loads(process.stdout)
        assert data["success"] is True
        for pkg in data["actions"]["LINK"]:
            if pkg["name"] == "bokeh":
                installed_bokeh_versions.append(pkg["version"])
                break
        else:
            raise AssertionError("Didn't find bokeh!")
    assert len(set(installed_bokeh_versions)) == 1


@pytest.mark.parametrize("use_shards", (True, False), ids=("use-shards", "no-use-shards"))
def test_update_from_latest_not_downgrade(
    tmp_env: TmpEnvFixture,
    conda_cli: CondaCLIFixture,
    use_shards: bool,
    monkeypatch,
) -> None:
    """Based on two issues where an upgrade caused a downgrade in a given package

    Suppose we have two python versions 3.11.2 and 3.11.3. The bug is when:
    $ conda install python | grep python
    python 3.11.3
    $ conda update python | grep python
    python 3.11.2

    Update should not downgrade the package
     - https://github.com/conda/conda-libmamba-solver/issues/71
     - https://github.com/conda/conda-libmamba-solver/issues/156
    """
    monkeypatch.setenv("CONDA_REPODATA_USE_SHARDS", str(use_shards))
    reset_context()
    with tmp_env(
        "--override-channels",
        "--channel=conda-forge",
        "--solver=libmamba",
        "python",
    ) as prefix:
        original_python = PrefixData(prefix).get("python")
        out, err, rc = conda_cli(
            "update",
            f"--prefix={prefix}",
            "--solver=libmamba",
            "--override-channels",
            "--channel=conda-forge",
            "python",
            "--json",
        )
        assert rc == 0
        result = json.loads(out)
        assert result["success"]
        if result.get("actions"):
            # If there were actions, Python MUST NOT be uninstalled, or if uninstalled,
            # it must be reinstalled with the same version.
            unlinked_python = next(
                (r for r in result["actions"]["UNLINK"] if r["name"] == "python"), None
            )
            linked_python = next(
                (r for r in result["actions"]["LINK"] if r["name"] == "python"), None
            )
            assert unlinked_python is None or linked_python["version"] == original_python.version


@pytest.mark.skipif(not on_linux, reason="Linux only")
def test_too_aggressive_update_to_conda_forge_packages(tmp_env: TmpEnvFixture) -> None:
    """
    Comes from report in https://github.com/conda/conda-libmamba-solver/issues/240
    We expect a minimum change to the 'base' environment if we only ask for a single package.
    conda classic would just change a few (<5) packages, but libmamba seemed to upgrade
    EVERYTHING it can to conda-forge.

    In July 2024 this test was updated so it updates ca-certificates instead of libzlib to account
    for differences in how conda-forge and defaults package this library.
    """
    with tmp_env("conda", "python", "--override-channels", "--channel=defaults") as prefix:
        cmd = (
            "install",
            "-p",
            prefix,
            "-c",
            "conda-forge",
            "ca-certificates",
            "--json",
            "--dry-run",
            "-y",
            "-vvv",
        )
        env = os.environ.copy()
        env.pop("CONDA_SOLVER", None)
        # libmamba seems to take these more seriously than conda... by default the aggressive
        # update list is ca-certificates, openssl and certifi. We clear it in this test so we
        # can only test the CLI specs _we_ pass.
        env["CONDA_AGGRESSIVE_UPDATE_PACKAGES"] = ""
        p_classic = conda_subprocess(*cmd, "--solver=classic", explain=True, env=env)
        p_libmamba = conda_subprocess(*cmd, "--solver=libmamba", explain=True, env=env)
        data_classic = json.loads(p_classic.stdout)
        data_libmamba = json.loads(p_libmamba.stdout)
        assert (
            len(data_libmamba.get("actions", {}).get("LINK", ()))
            <= len(data_classic.get("actions", {}).get("LINK", ()))
            <= 1
        )


@pytest.mark.skipif(context.subdir != "linux-64", reason="Linux-64 only")
def test_pinned_with_cli_build_string(tmp_env: TmpEnvFixture) -> None:
    specs = (
        "scipy=1.7.3=py37hf2a6cf1_0",
        "python=3.7.3",
        "pandas=1.2.5=py37h295c915_0",
    )
    channels = (
        "--override-channels",
        "--channel=conda-forge",
        "--channel=defaults",
    )
    with tmp_env(*specs, *channels) as prefix:
        Path(prefix, "conda-meta").mkdir(exist_ok=True)
        Path(prefix, "conda-meta", "pinned").write_text(
            dedent(
                """
                python ==3.7.3
                pandas ==1.2.5 py37h295c915_0
                scipy ==1.7.3 py37hf2a6cf1_0
                """
            ).lstrip()
        )
        # We ask for the same packages or name-only, it should be compatible
        for valid_specs in (specs, ("python", "pandas", "scipy")):
            p = conda_subprocess(
                "install",
                "-p",
                prefix,
                *valid_specs,
                *channels,
                "--dry-run",
                "--json",
                explain=True,
                check=False,
            )
            data = json.loads(p.stdout)
            assert data.get("success")
            assert data["message"] == "All requested packages already installed."

        # However if we ask for a different version, it should fail
        invalid_specs = ("python=3.8", "pandas=1.2.4", "scipy=1.7.2")
        p = conda_subprocess(
            "install",
            "-p",
            prefix,
            *invalid_specs,
            *channels,
            "--dry-run",
            "--json",
            explain=True,
            check=False,
        )
        data = json.loads(p.stdout)
        assert not data.get("success")
        assert data["exception_name"] == "SpecsConfigurationConflictError"

        non_existing_specs = ("python=0", "pandas=1000", "scipy=24")
        p = conda_subprocess(
            "install",
            "-p",
            prefix,
            *non_existing_specs,
            *channels,
            "--dry-run",
            "--json",
            explain=True,
            check=False,
        )
        data = json.loads(p.stdout)
        assert not data.get("success")
        # Conda 2026 1Q renames exception to PackagesNotFoundInChannelError
        assert re.match("PackagesNotFound.*Error", data["exception_name"])


@pytest.mark.usefixtures("historical_python_subdir")
def test_constraining_pin_and_requested():
    env = os.environ.copy()
    env["CONDA_PINNED_PACKAGES"] = "python=3.10"

    # This should fail because it contradicts the pinned packages
    p = conda_subprocess(
        "create",
        "-n",
        "unused",
        "--dry-run",
        "--json",
        "python=3.11",
        "--override-channels",
        "-c",
        "conda-forge",
        env=env,
        explain=True,
        check=False,
    )
    data = json.loads(p.stdout)
    assert not data.get("success")
    assert data["exception_name"] == "SpecsConfigurationConflictError"

    # This is ok because it's a no-op
    p = conda_subprocess(
        "create",
        "-n",
        "unused",
        "--dry-run",
        "--json",
        "python",
        env=env,
        explain=True,
        check=False,
    )
    data = json.loads(p.stdout)
    assert data.get("success")
    assert data.get("dry_run")


def test_locking_pins(
    monkeypatch: MonkeyPatch,
    tmp_env: TmpEnvFixture,
    conda_cli: CondaCLIFixture,
) -> None:
    monkeypatch.setenv("CONDA_PINNED_PACKAGES", "zlib")
    with tmp_env("zlib") as prefix:
        # Should install just fine
        zlib = PrefixData(prefix).get("zlib")
        assert zlib

        # This should fail because it contradicts the lock packages
        out, err, retcode = conda_cli(
            "install",
            f"--prefix={prefix}",
            "--dry-run",
            "zlib=1.2.11",
            "--json",
            raises=SpecsConfigurationConflictError,
        )
        assert str(zlib) in retcode.value.dump_map()["error"]

        # This is a no-op and ok. It won't involve changes.
        try:
            out, err, retcode = conda_cli(
                "install",
                f"--prefix={prefix}",
                "zlib",
                "--dry-run",
                "--json",
            )
        except DryRunExit:
            assert True
        else:
            data = json.loads(out)
            assert data.get("success")
            assert data["message"] == "All requested packages already installed."


def test_ca_certificates_pins(tmp_env: TmpEnvFixture, conda_cli: CondaCLIFixture) -> None:
    ca_certificates_pin = "ca-certificates=2025"
    with tmp_env() as prefix:
        Path(prefix, "conda-meta").mkdir(exist_ok=True)
        Path(prefix, "conda-meta", "pinned").write_text(f"{ca_certificates_pin}\n")

        for cli_spec in (
            "ca-certificates",
            "ca-certificates=2025",
            "ca-certificates>0",
            "ca-certificates<2026",
            "ca-certificates!=2024",
        ):
            out, err, retcode = conda_cli(
                "install",
                f"--prefix={prefix}",
                cli_spec,
                "--dry-run",
                "--json",
                "--override-channels",
                "--channel=conda-forge",
                raises=DryRunExit,
            )
            data = json.loads(out)
            assert data.get("success")
            assert data.get("dry_run")

            for pkg in data["actions"]["LINK"]:
                if pkg["name"] == "ca-certificates":
                    assert pkg["version"].startswith("2025."), cli_spec
                    break
            else:
                raise AssertionError("ca-certificates not found in LINK actions")


@pytest.mark.skipif(
    context.subdir == "osx-arm64", reason="python=2.7 not available in this platform"
)
@pytest.mark.usefixtures("historical_python_subdir")
def test_python_update_should_not_uninstall_history(
    tmp_env: TmpEnvFixture,
    conda_cli: CondaCLIFixture,
) -> None:
    """
    https://github.com/conda/conda-libmamba-solver/issues/341

    Original report complained about an upgrade to Python 3.12 removing numpy from the
    (originally) py311 environment because at that point in time numpy for py312 was not yet
    available in defaults. Since at some point it will be, we will test for similar behavior
    here, but in a way that we know will never be reverted: typing_extensions being available for
    Python 2.7.

    Given a Python 3.8 + typing-extensions environment, the solver should not allow us to
    change to Python 2.7 because typing-extensions is in history, and the only solution to get
    Python 2.7 is to remove it. Hence, we expect a conflict that mentions both.
    """
    channels = "--override-channels", "-c", "conda-forge"
    solver = "--solver", "libmamba"
    with tmp_env("python=3.8", "typing_extensions>=4.8", *channels, *solver) as prefix:
        assert package_is_installed(prefix, "python=3.8")
        assert package_is_installed(prefix, "typing_extensions>=4.8")
        with pytest.raises(
            LibMambaUnsatisfiableError,
            match=r"python 2\.7.|\n*typing_extensions",
        ):
            conda_cli(
                "install",
                f"--prefix={prefix}",
                "python=2.7",
                *channels,
                *solver,
                "--dry-run",
            )


@pytest.mark.usefixtures("historical_python_subdir")
def test_python_downgrade_with_pins_removes_truststore(tmp_env: TmpEnvFixture) -> None:
    """
    https://github.com/conda/conda-libmamba-solver/issues/354
    """
    channels = "--override-channels", "-c", "conda-forge"
    solver = "--solver", "libmamba"
    with tmp_env("python=3.10", "conda", *channels, *solver) as prefix:
        zstd_version = PrefixData(prefix).get("zstd").version
        for pin in (None, "zstd", f"zstd={zstd_version}"):
            env = os.environ.copy()
            if pin:
                env["CONDA_PINNED_PACKAGES"] = pin
            p = conda_subprocess(
                "install",
                f"--prefix={prefix}",
                *channels,
                *solver,
                "--dry-run",
                "--json",
                "python=3.9",
                env=env,
                check=False,
            )
            data = json.loads(p.stdout)
            assert p.returncode == 0
            assert data.get("success")
            assert data.get("dry_run")
            link_dict = {pkg["name"]: pkg for pkg in data["actions"]["LINK"]}
            unlink_dict = {pkg["name"]: pkg for pkg in data["actions"]["UNLINK"]}
            assert link_dict["python"]["version"].startswith("3.9.")
            assert "truststore" in unlink_dict
            if pin:
                # shouldn't have changed!
                assert "zstd" not in link_dict
                assert "zstd" not in unlink_dict


@pytest.mark.parametrize("spec", ("__glibc", "__unix", "__linux", "__osx", "__win"))
def test_install_virtual_packages(conda_cli: CondaCLIFixture, spec: str) -> None:
    """
    Ensures a solver knows how to deal with virtual specs in the CLI.
    This mean succeeding only if the virtual package is available.
    https://github.com/conda/conda-libmamba-solver/issues/480

    TODO: Remove once https://github.com/conda/conda/pull/13784 is merged
    """
    if any(
        [
            on_linux and spec in ("__glibc", "__unix", "__linux"),
            on_mac and spec in ("__unix", "__osx"),
            on_win and spec == "__win",
        ]
    ):
        raises = DryRunExit  # success
    else:
        raises = (UnsatisfiableError, PackagesNotFoundError)
    conda_cli("create", "--dry-run", "--offline", spec, raises=raises)


@pytest.mark.parametrize(
    "cuda_version,called_from_conda_build,expect_error",
    [
        pytest.param("12.0", False, True, id="unsatisfied"),
        pytest.param("13.0", False, False, id="satisfied"),
        pytest.param("12.0", True, True, id="conda-build-unsatisfied"),
    ],
)
def test_constrains_virtual_package(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
    cuda_version: str,
    called_from_conda_build: bool,
    expect_error: bool,
) -> None:
    """
    conda/conda#10803 regression: a package whose constrains reference a virtual
    package (e.g. __cuda>=13) must cause an unsatisfiable error when the host
    virtual package version is too low (__cuda==12), not silently succeed.
    """
    monkeypatch.setenv("CONDA_OVERRIDE_CUDA", cuda_version)
    monkeypatch.setenv("CONDA_PKGS_DIRS", str(tmp_path / "pkgs"))
    monkeypatch.setenv("CONDA_PLUGINS_USE_SHARDED_REPODATA", "0")
    if called_from_conda_build:
        monkeypatch.setattr(Solver, "_called_from_conda_build", lambda self: True)
    reset_context()
    record = {
        "name": "needs-cuda13",
        "version": "1.0",
        "build": "0",
        "build_number": 0,
        "noarch": "generic",
        "constrains": ["__cuda>=13"],
        "depends": [],
        "md5": "0" * 32,
        "sha256": "0" * 64,
    }
    noarch = tmp_path / "noarch"
    noarch.mkdir()
    (noarch / "repodata.json").write_text(
        json.dumps(
            {
                "info": {"subdir": "noarch"},
                "packages": {"needs-cuda13-1.0-0.tar.bz2": record},
                "packages.conda": {},
            }
        )
    )

    solver = Solver(
        prefix=tmp_path / "env",
        channels=[str(tmp_path)],
        specs_to_add=["needs-cuda13"],
        command="create",
    )
    if expect_error:
        error_type = (
            DependencyNeedsBuildingError if called_from_conda_build else LibMambaUnsatisfiableError
        )
        with pytest.raises(error_type):
            solver.solve_final_state()
    else:
        records = solver.solve_final_state()
        assert any(r.name == "needs-cuda13" for r in records)

    conda_meta = tmp_path / "env" / "conda-meta"
    conda_meta.mkdir(parents=True, exist_ok=True)
    (conda_meta / "needs-cuda13-1.0-0.json").write_text(
        json.dumps(
            {
                **record,
                "files": [],
                "paths_data": {"paths_version": 1, "paths": []},
                "requested_spec": "needs-cuda13",
                "requested_specs": ["needs-cuda13"],
            }
        )
    )
    assert PrefixData(tmp_path / "env").get("needs-cuda13")
    records = Solver(
        prefix=tmp_path / "env",
        channels=[str(tmp_path)],
        specs_to_remove=["needs-cuda13"],
        command="remove",
    ).solve_final_state()
    assert not any(r.name == "needs-cuda13" for r in records)


@pytest.mark.parametrize("restore_credentials", [True, False])
@pytest.mark.parametrize(
    "username,password",
    [
        ("user", "pass%23word"),
        ("user", "pass%3Fword"),
        ("user", "pass%2Fword"),
        ("user", "pass%25word"),
        ("user", "pass%3Aword"),
        ("user", "pass%40word"),
        ("user%23name", "password"),
    ],
)
def test_package_urls_preserve_encoded_credentials(
    tmp_path: Path, username: str, password: str, restore_credentials: bool
) -> None:
    base = "https://example.invalid/channel/noarch"
    authenticated = f"https://{username}:{password}@example.invalid/channel/noarch"
    package_path = "/example-1%210-0.conda?key=a%23b%26c"
    pkg = PackageInfo(
        name="example",
        version="1!0",
        build_string="0",
        build_number=0,
        channel=base,
        platform="noarch",
        filename="example-1!0-0.conda",
        package_url=(base if restore_credentials else authenticated) + package_path,
    )
    index = SimpleNamespace(
        repos=[SimpleNamespace(url_no_cred=base, url_w_cred=authenticated)]
        if restore_credentials
        else []
    )
    solver = Solver(prefix=tmp_path / "env", channels=[])

    record = solver._package_info_to_package_record(pkg, index)

    assert record.url == authenticated + "/example-1!0-0.conda?key=a%23b%26c"
    parsed = urlparse(record.url)
    assert parsed.hostname == "example.invalid"
    assert parsed.username == username
    assert parsed.password == password


@pytest.mark.parametrize("md5, sha256", [("", ""), ("a" * 32, "b" * 64)])
def test_package_record_checksums(tmp_path: Path, md5: str, sha256: str) -> None:
    """libmamba reports a missing checksum as "", which must not end up in the record."""
    pkg = PackageInfo(
        name="example",
        version="1.0",
        build_string="0",
        build_number=0,
        channel="https://example.invalid/channel",
        platform="noarch",
        filename="example-1.0-0.conda",
        package_url="https://example.invalid/channel/noarch/example-1.0-0.conda",
        md5=md5,
        sha256=sha256,
    )
    solver = Solver(prefix=tmp_path / "env", channels=[])

    record = solver._package_info_to_package_record(pkg, SimpleNamespace(repos=[]))

    assert record.dump().get("md5") == (md5 or None)
    assert record.dump().get("sha256") == (sha256 or None)


def test_urls_are_percent_decoded(tmp_path: Path) -> None:
    solver = Solver(
        prefix=tmp_path,
        channels=["conda-forge"],
        subdirs=("win-64", "noarch") if context.subdir == "win-arm64" else None,
        specs_to_add=["x264"],
        command="create",
    )
    records = solver.solve_final_state()
    for record in records:
        if record.name == "x264":
            print(record.url)
            assert "!" in record.url
            assert "%" not in record.url
            break
    else:
        pytest.fail("Solution didn't include x264")


def test_prune_existing_env(
    conda_cli: CondaCLIFixture,
    tmp_path: Path,
    tmp_env: TmpEnvFixture,
) -> None:
    """
    https://github.com/conda/conda-libmamba-solver/issues/595
    """
    (tmp_path / "env.yml").write_text(
        dedent(
            """
        channels:
        - defaults
        dependencies:
        - ca-certificates
        """
        )
    )
    with tmp_env("zstd") as prefix:
        out, err, rc = conda_cli(
            "env",
            "update",
            f"--prefix={prefix}",
            f"--file={tmp_path / 'env.yml'}",
            "--prune",
        )
        assert rc == 0
        PrefixData._cache_.clear()
        assert not PrefixData(prefix).get("zstd", None)
        assert PrefixData(prefix).get("ca-certificates")


def test_prune_existing_env_dependencies_are_solved(
    conda_cli: CondaCLIFixture,
    tmp_path: Path,
    tmp_env: TmpEnvFixture,
) -> None:
    """
    https://github.com/conda/conda-libmamba-solver/issues/595
    """
    python_version, numpy_version = (
        ("3.14", "2.5.3") if context.subdir == "win-arm64" else ("3.13", "2.2.2")
    )
    (tmp_path / "env.yml").write_text(
        dedent(
            f"""
            channels:
            - conda-forge
            dependencies:
            - python={python_version}
            - numpy={numpy_version}
            """
        )
    )
    with tmp_env(f"python={python_version}") as prefix:
        out, err, rc = conda_cli(
            "env",
            "update",
            f"--prefix={prefix}",
            f"--file={tmp_path / 'env.yml'}",
            "--prune",
            "-vv",
        )
        print(out)
        print(err, file=sys.stderr)
        assert rc == 0
        PrefixData._cache_.clear()
        assert PrefixData(prefix).get("python").version.startswith(python_version)
        assert PrefixData(prefix).get("numpy")
        out, err, rc = conda_cli("run", f"--prefix={prefix}", "python", "-c", "import numpy")
        print(out)
        print(err, file=sys.stderr)
        assert rc == 0


def test_satisfied_skip_solve_matchspec(
    conda_cli: CondaCLIFixture, tmp_env: TmpEnvFixture
) -> None:
    with tmp_env("ca-certificates") as prefix:
        conda_cli(
            "install",
            f"--prefix={prefix}",
            "--satisfied-skip-solve",
            "ca-certificates>10000",
            raises=PackagesNotFoundError,
        )


# @pytest.mark.skipif(context.subdir != "linux-64", reason="Linux x64 only")
@pytest.mark.parametrize(
    "specs",
    (
        pytest.param(("pytorch", "torchvision>0.12"), id="pytorch"),
        pytest.param(("pytorch>0", "torchvision>0.12"), id="pytorch>0"),
        pytest.param(("pytorch=2", "torchvision>0.12"), id="pytorch=2"),
    ),
)
def test_pytorch_gpu(specs):
    """
    https://github.com/conda/conda-libmamba-solver/issues/646

    This test must run in a subprocess because it's sensitive to side effects
    from other tests. There must be some global state in the libmamba Database / Pool
    objects. When run in isolation, it always passed.
    """
    env = os.environ.copy()
    env["CONDA_OVERRIDE_CUDA"] = "12.6"
    # Recent conda-forge CUDA builds (e.g. torchvision -> libcudnn -> cuda-arch) require the
    # `__cuda_arch` virtual package, provided by the `nvidia-virtual-packages` plugin.
    # Without it, the CUDA builds cannot be installed and the solver falls back to CPU builds.
    # https://github.com/conda-forge/cudnn-feedstock/issues/157
    env["CONDA_OVERRIDE_CUDA_ARCH"] = "8.0"
    env["CONDA_OVERRIDE_GLIBC"] = "2.30"
    env["CONDA_OVERRIDE_LINUX"] = "5.15.167.4"
    env["CONDA_OVERRIDE_ARCHSPEC"] = "skylake"
    p = conda_subprocess(
        "create",
        "--dry-run",
        "--override-channels",
        "--channel=conda-forge",
        "--platform=linux-64",
        "--json",
        *specs,
        env=env,
    )
    result = json.loads(p.stdout)
    assert result["success"]
    for record in result["actions"]["LINK"]:
        if record["name"] == "pytorch":
            print(record)
            assert "cuda" in record["build_string"]
            break
    else:
        raise AssertionError("No pytorch found")


_CROSS_PLATFORM_TARGET = "linux-64" if context.subdir != "linux-64" else "win-64"


@pytest.mark.parametrize(
    "subdirs,expected_platform",
    (
        pytest.param(
            (_CROSS_PLATFORM_TARGET, "noarch"),
            _CROSS_PLATFORM_TARGET,
            id="cross-platform-target",
        ),
        pytest.param(
            ("noarch",),
            context.subdir,
            id="noarch-only-fallback",
        ),
    ),
)
def test_cross_platform_spinner_message(
    tmp_path: Path,
    subdirs: tuple[str, ...],
    expected_platform: str,
) -> None:
    """
    https://github.com/conda/conda-libmamba-solver/pull/911

    The ``Platform:`` line of the metadata-collection spinner message should
    show the first non-``noarch`` entry of ``self.subdirs`` (the actual
    target platform during cross-platform export) and fall back to
    ``context.subdir`` when ``self.subdirs`` only contains ``noarch``.
    """
    from conda.models.channel import Channel

    solver = Solver(
        prefix=tmp_path,
        channels=["conda-forge"],
        specs_to_add=["tzdata"],
        command="create",
    )
    # Assign after construction so the noarch-only case bypasses the
    # ``next(s for s in self.subdirs if s != "noarch")`` call in ``__init__``.
    solver.subdirs = subdirs
    message = solver._collect_all_metadata_spinner_message(channels=[Channel("conda-forge")])
    assert f"Platform: {expected_platform}" in message
    assert "Platform: noarch" not in message


def test_channel_subdir_set_correctly(tmp_env: TmpEnvFixture) -> None:
    """
    https://github.com/conda/conda-libmamba-solver/issues/662
    """
    with tmp_env(
        "--override-channels",
        "--channel=conda-forge",
        "--solver=libmamba",
        "tzdata",
        "bzip2",
    ) as prefix:
        cm_path: Path = prefix / "conda-meta"
        for prec_path in cm_path.glob("*.json"):
            if prec_path.name.startswith("bzip2-"):
                payload = json.loads(prec_path.read_text())
                assert not payload["channel"].endswith("noarch")
            if prec_path.name.startswith("tzdata-"):
                payload = json.loads(prec_path.read_text())
                assert payload["channel"].endswith("noarch")


def test_python_site_packages_path(tmp_env: TmpEnvFixture) -> None:
    python_version = "3.14" if context.subdir == "win-arm64" else "3.13"
    with tmp_env(
        "--override-channels",
        "--channel=conda-forge",
        "--solver=libmamba",
        f"python-freethreading={python_version}",
    ) as prefix:
        PrefixData._cache_.clear()
        prec = PrefixData(prefix).get("python")
        assert prec.name == "python"
        assert prec.version.startswith(python_version)
        if python_site_packages_path_support:
            if context.subdir.startswith("win"):
                assert prec.python_site_packages_path == "Lib/site-packages"
            else:
                assert (
                    prec.python_site_packages_path == f"lib/python{python_version}t/site-packages"
                )
        else:
            assert prec.python_site_packages_path is None


@pytest.mark.skipif(on_win, reason="Missing free-threaded Python build?")
@pytest.mark.parametrize("shards", (True, False))
def test_track_features_recorded_correctly(tmp_env, monkeypatch, shards):
    monkeypatch.setenv("CONDA_REPODATA_USE_SHARDS", "1" if shards else "0")
    reset_context()
    with tmp_env("python=3.14=*_cp314t", "--override-channels", "-c", "conda-forge") as prefix:
        python = PrefixData(prefix).get("python")
        print(
            json.dumps(
                {k: v for k, v in python.dump().items() if k not in ("files", "paths_data")},
                indent=2,
            )
        )
        tf = python.track_features
        assert tf == ("py_freethreading",)


def _write_channel(path: Path, records: list[dict]) -> str:
    """Write a local channel with ``records`` in ``context.subdir`` and an empty noarch."""
    for subdir, packages in ((context.subdir, records), ("noarch", [])):
        (path / subdir).mkdir(parents=True)
        (path / subdir / "repodata.json").write_text(
            json.dumps(
                {
                    "info": {"subdir": subdir},
                    "packages": {},
                    "packages.conda": {
                        f"{r['name']}-{r['version']}-{r['build']}.conda": {
                            "depends": [],
                            "md5": "0" * 32,
                            "sha256": "0" * 64,
                            "subdir": subdir,
                            **r,
                        }
                        for r in packages
                    },
                }
            )
        )
    return path.as_uri()


@pytest.mark.parametrize("ft_first", (True, False), ids=("ft-first", "gil-first"))
@pytest.mark.parametrize("with_defaults", (True, False), ids=("cf+main", "cf"))
def test_track_features_dependency_not_cancelled_by_lower_priority_channel(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
    with_defaults: bool,
    ft_first: bool,
) -> None:
    """
    https://github.com/conda/conda-libmamba-solver/issues/1042

    ``python=3.14 numpy`` must pick the GIL build regardless of channel composition.

    numpy has two variants with the same version, build number and (truncated to
    seconds) timestamp; they differ only in ``python_abi *_cp314`` vs ``*_cp314t``.
    The only thing that de-prioritizes the free-threaded numpy is that every
    ``python_abi *_cp314t`` provider has ``track_features``.

    Before AnacondaRecipes/repodata-hotfixes#351, ``pkgs/main`` shipped
    ``python_abi *_cp314t`` without ``track_features``. The conda libsolv patch
    considered providers from every repo, so this lower-priority, never-selected
    record cancelled the penalty, the comparison fell through to an unstable
    timestamp tie-break, and the free-threaded build was selected. The patched
    libsolv only considers providers from the highest-priority repo.
    """
    monkeypatch.setenv("CONDA_PKGS_DIRS", str(tmp_path / "pkgs"))
    monkeypatch.setenv("CONDA_REPODATA_USE_SHARDS", "0")
    monkeypatch.setenv("CONDA_CHANNEL_PRIORITY", "flexible")
    # the synthetic channels have no pip; condarc-defaults enables this
    monkeypatch.setenv("CONDA_ADD_PIP_AS_PYTHON_DEPENDENCY", "false")
    reset_context()

    numpy_gil = {
        "name": "numpy",
        "version": "2.5.2",
        "build": "py314_gil_1",
        "build_number": 1,
        "depends": ["python", "python_abi 3.14.* *_cp314"],
        "timestamp": 1788129265176,
    }
    numpy_ft = {
        "name": "numpy",
        "version": "2.5.2",
        "build": "py314_ft_1",
        "build_number": 1,
        "depends": ["python", "python_abi 3.14.* *_cp314t"],
        "timestamp": 1788129265997,
    }
    conda_forge = [
        {
            "name": "python",
            "version": "3.14.7",
            "build": "h0_106_cp314",
            "build_number": 106,
            "depends": ["python_abi 3.14.* *_cp314"],
        },
        {
            "name": "python",
            "version": "3.14.7",
            "build": "h0_6_cp314t",
            "build_number": 6,
            "depends": ["python_abi 3.14.* *_cp314t"],
            "track_features": "py_freethreading",
        },
        {
            "name": "python_abi",
            "version": "3.14",
            "build": "8_cp314",
            "build_number": 8,
        },
        {
            "name": "python_abi",
            "version": "3.14",
            "build": "8_cp314t",
            "build_number": 8,
            "track_features": "freethreading",
        },
        *((numpy_ft, numpy_gil) if ft_first else (numpy_gil, numpy_ft)),
    ]
    # pkgs/main before the hotfix: free-threaded python_abi without track_features
    main = [
        {"name": "python_abi", "version": "3.14", "build": "0_cp314", "build_number": 0},
        {"name": "python_abi", "version": "3.14", "build": "0_cp314t", "build_number": 0},
    ]

    channels = [_write_channel(tmp_path / "conda-forge", conda_forge)]
    if with_defaults:
        channels.append(_write_channel(tmp_path / "main", main))

    solver = Solver(
        prefix=tmp_path / "env",
        channels=channels,
        subdirs=(context.subdir, "noarch"),
        specs_to_add=["python=3.14", "numpy"],
        command="create",
    )
    records = {r.name: r for r in solver.solve_final_state()}

    assert records["numpy"].build == numpy_gil["build"]
    assert records["python"].build == "h0_106_cp314"
    assert records["python_abi"].build == "8_cp314"


def test_versioned_python_decided_before_dependents(
    monkeypatch: MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    https://github.com/conda/conda-libmamba-solver/issues/1042

    ``python=3.14 pandas`` must pick the GIL build, as with conda-forge's
    ``pandas-3.0.5-py314h3dd0261_1`` (cp314t) vs. ``py314he609de1_0`` (cp314).

    The free-threaded pandas has the higher build number, and libsolv compares build
    numbers before the track_features of a candidate's dependencies. If pandas' job is
    decided first (name order: pandas < python), the free-threaded pandas wins and drags
    in the free-threaded python. With python decided first, python's own track_features
    penalty picks the GIL python, and only the GIL pandas remains installable.
    """
    monkeypatch.setenv("CONDA_PKGS_DIRS", str(tmp_path / "pkgs"))
    monkeypatch.setenv("CONDA_REPODATA_USE_SHARDS", "0")
    monkeypatch.setenv("CONDA_ADD_PIP_AS_PYTHON_DEPENDENCY", "false")
    reset_context()

    records = [
        {
            "name": "python",
            "version": "3.14.7",
            "build": "h0_106_cp314",
            "build_number": 106,
            "depends": ["python_abi 3.14.* *_cp314"],
        },
        {
            "name": "python",
            "version": "3.14.7",
            "build": "h0_6_cp314t",
            "build_number": 6,
            "depends": ["python_abi 3.14.* *_cp314t"],
            "track_features": "py_freethreading",
        },
        {"name": "python_abi", "version": "3.14", "build": "8_cp314", "build_number": 8},
        {
            "name": "python_abi",
            "version": "3.14",
            "build": "8_cp314t",
            "build_number": 8,
            "track_features": "freethreading",
        },
        {
            "name": "pandas",
            "version": "3.0.5",
            "build": "py314_gil_0",
            "build_number": 0,
            "depends": ["python 3.14.* *_cp314", "python_abi 3.14.* *_cp314"],
        },
        {
            "name": "pandas",
            "version": "3.0.5",
            "build": "py314_ft_1",
            "build_number": 1,
            "depends": ["python 3.14.* *_cp314t", "python_abi 3.14.* *_cp314t"],
        },
    ]
    solver = Solver(
        prefix=tmp_path / "env",
        channels=[_write_channel(tmp_path / "channel", records)],
        subdirs=(context.subdir, "noarch"),
        specs_to_add=["python=3.14", "pandas"],
        command="create",
    )
    solved = {r.name: r for r in solver.solve_final_state()}

    assert solved["pandas"].build == "py314_gil_0"
    assert solved["python"].build == "h0_106_cp314"
    assert solved["python_abi"].build == "8_cp314"


@pytest.mark.parametrize("python_first", (True, False))
def test_sort_request_jobs(python_first: bool) -> None:
    """
    Jobs follow libmamba's ``Request::Job`` variant order, then name. With ``python_first``,
    a ``python`` spec with a version or build constraint goes first.
    """
    jobs = {
        Request.Pin: ["zlib 1.*", "abc 1.*"],
        Request.Install: ["torchvision>0.12", "python=3.14", "pytorch", "__cuda==12.6=0"],
        Request.Update: ["python", "numpy"],
    }
    install = ["__cuda==12.6=0", "python=3.14", "pytorch", "torchvision>0.12"]
    if python_first:
        install = ["python=3.14", "__cuda==12.6=0", "pytorch", "torchvision>0.12"]
    assert Solver._sort_request_jobs(jobs, python_first) == {
        Request.Install: install,
        Request.Update: ["numpy", "python"],
        Request.Pin: ["abc 1.*", "zlib 1.*"],
    }
    # dict order matters, not only content
    assert list(Solver._sort_request_jobs(jobs, python_first)) == [
        Request.Install,
        Request.Update,
        Request.Pin,
    ]


@pytest.mark.parametrize(
    "jobs,track_features,expected",
    (
        pytest.param(
            {Request.Install: ["python=3.14", "pandas"]}, ([], ["py_freethreading"]), True
        ),
        pytest.param({Request.Update: ["python=3.14"]}, ([], ["py_freethreading"]), True),
        # defaults spells the feature differently
        pytest.param({Request.Install: ["python=3.14"]}, ([], ["free-threading"]), True),
        # python=3.8 lumen (test_old_panel): old conda-forge has pypy builds with
        # track_features "pypy"; that is not a reason to decide python first
        pytest.param({Request.Install: ["python=3.8", "lumen"]}, ([], ["pypy"]), False),
        pytest.param({Request.Install: ["python=3.8", "lumen"]}, ([], []), False),
        # explicit opt-in: every candidate has track_features, nothing to choose
        pytest.param(
            {Request.Install: ["python=3.14=*_cp314t"]},
            (["py_freethreading"], ["py_freethreading"]),
            False,
        ),
        # name-only python and python in non-deciding jobs never go first
        pytest.param({Request.Install: ["python", "pandas"]}, ([], ["py_freethreading"]), False),
        pytest.param({Request.Pin: ["python 3.14.*"]}, ([], ["py_freethreading"]), False),
        pytest.param({Request.Freeze: ["python=3.14"]}, ([], ["py_freethreading"]), False),
    ),
)
def test_python_variant_in_question(
    jobs: dict, track_features: tuple[list[str], ...], expected: bool
) -> None:
    def packages_matching(spec):
        assert str(spec.name) == "python"
        return [SimpleNamespace(track_features=tf) for tf in track_features]

    index = SimpleNamespace(db=SimpleNamespace(packages_matching=packages_matching))
    solver = Solver(prefix="/tmp/unused", channels=[])
    assert solver._python_variant_in_question(jobs, index) is expected


@pytest.mark.parametrize(
    "conda_self_installed,frozen,expected_message",
    (
        pytest.param(True, False, "conda self update", id="conda-self installed, not frozen"),
        pytest.param(True, True, "conda self update", id="conda-self installed, frozen"),
        pytest.param(
            False,
            True,
            "conda update -n base -c test-channel conda --override-frozen",
            id="conda-self absent, frozen",
        ),
        pytest.param(
            False,
            False,
            "conda update -n base -c test-channel conda",
            id="conda-self absent, not frozen",
        ),
    ),
)
def test_notify_conda_outdated(
    monkeypatch: MonkeyPatch,
    capsys: pytest.CaptureFixture,
    tmp_path: Path,
    conda_self_installed: bool,
    frozen: bool,
    expected_message: str,
) -> None:
    """
    Tests the notify conda outdated message.
    - 'conda self update' whenever the 'conda-self' plugin is installed
    - 'conda update ... --override-frozen' when 'conda-self' is absent and the prefix
      is frozen (a plain update is blocked in that case).
    - a plain 'conda update ...' when 'conda-self' is absent and the prefix isn't frozen.
    """
    channel_name = "test-channel"

    class FakePrefixData:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def get(self, name, default=None):
            if name == "conda":
                return SimpleNamespace(channel=SimpleNamespace(canonical_name=channel_name))
            if name == "conda-self":
                return SimpleNamespace() if conda_self_installed else None
            return default

        def is_frozen(self) -> bool:
            return frozen

    monkeypatch.setattr("conda_libmamba_solver.solver.PrefixData", FakePrefixData)
    monkeypatch.setenv("CONDA_NOTIFY_OUTDATED_CONDA", "true")
    monkeypatch.setenv("CONDA_QUIET", "false")
    reset_context()

    solver = Solver(prefix=str(tmp_path), channels=[channel_name])
    # Setup fake index with a newer version of conda available.
    fake_index = SimpleNamespace(
        channels=[SimpleNamespace(canonical_name=channel_name)],
        search=lambda spec: [SimpleNamespace(version="99999.1.0")],
    )

    solver._notify_conda_outdated(None, index=fake_index, final_state=[])

    stderr = capsys.readouterr().err
    assert "A newer version of conda exists" in stderr
    assert f"$ {expected_message}" in stderr


def test_parse_problems_reports_all_missing_packages() -> None:
    """
    Ensure that all not found packages are included in the "not_found"
    packages report.
    """

    class FakeUnsolvable:
        def problems(self, db) -> list[str]:
            # libmamba v2 emits one "unsupported request" line per missing spec
            return ["unsupported request", "unsupported request", "unsupported request"]

        def explain_problems(self, db, format) -> str:
            return dedent(
                """
                Cannot install because no candidates were found for:
                ├─ package-one does not exist
                ├─ package-two does not exist
                └─ package-three does not exist
                """
            )

    parsed = Solver._parse_problems(FakeUnsolvable(), db=None)

    assert set(parsed["not_found"]) == {"package-one", "package-two", "package-three"}


@pytest.mark.parametrize(
    "spec,expected",
    [
        (["dep", ">=1.0,<2"], "dep[version='>=1.0,<2']"),
        (["dep", "=1.2", "*"], "dep=1.2"),
        ("dep-1.0-b3", "dep==1.0=b3"),
        (["dep", '>=1.0,<2[build_number=">=2"],'], "dep[version='>=1.0,<2',build_number='>=2']"),
        (["dep", "1.0", 'b3[build_number=">=2"]'], "dep[version=1.0,build=b3,build_number='>=2']"),
    ],
)
def test_matchspec_from_error_str(spec: str | list[str], expected: str) -> None:
    """
    https://github.com/conda/conda-libmamba-solver/issues/1165

    libsolv prints bracket fields inside the last word of a spec.
    """
    assert Solver._matchspec_from_error_str(spec) == MatchSpec(expected)


def test_install_dependency_with_bracket_field(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """
    The solve has to change an installed package, so libsolv reports a problem that
    prints the bracket dependency of ``top``. Parsing that problem must not crash.
    """
    monkeypatch.setenv("CONDA_PKGS_DIRS", str(tmp_path / "pkgs"))
    monkeypatch.setenv("CONDA_REPODATA_USE_SHARDS", "0")
    reset_context()
    installed = {
        "name": "libsqlite",
        "version": "1.0",
        "build": "c",
        "build_number": 0,
        "constrains": ["icu <0.0a0"],
    }
    records = [
        installed,
        {"name": "libsqlite", "version": "1.0", "build": "n", "build_number": 1},
        {"name": "icu", "version": "79.1", "build": "0", "build_number": 0},
        {
            "name": "top",
            "version": "1.0",
            "build": "0",
            "build_number": 0,
            "depends": ['dep >=1.0,<2[build_number=">=2"]'],
        },
        *(
            {
                "name": "dep",
                "version": "1.0",
                "build": f"b{n}",
                "build_number": n,
                "depends": ["icu >=79.1,<80"],
            }
            for n in range(4)
        ),
    ]
    channel = _write_channel(tmp_path / "channel", records)
    conda_meta = tmp_path / "env" / "conda-meta"
    conda_meta.mkdir(parents=True)
    (conda_meta / "history").touch()
    (conda_meta / "libsqlite-1.0-c.json").write_text(
        json.dumps(
            {
                **installed,
                "depends": [],
                "subdir": context.subdir,
                "channel": channel,
                "url": f"{channel}/{context.subdir}/libsqlite-1.0-c.conda",
                "md5": "0" * 32,
                "sha256": "0" * 64,
                "files": [],
                "paths_data": {"paths_version": 1, "paths": []},
                "requested_spec": "libsqlite",
            }
        )
    )
    solver = Solver(
        prefix=tmp_path / "env",
        channels=[channel],
        subdirs=(context.subdir, "noarch"),
        specs_to_add=["top"],
        command="install",
    )
    # conda install tries a frozen solve first
    records = solver.solve_final_state(update_modifier=UpdateModifier.FREEZE_INSTALLED)
    solved = {r.name: r for r in records}

    assert solved["dep"].build_number == 3
    assert solved["libsqlite"].build == "n"


@pytest.mark.parametrize("max_attempts", [None, "1", "2", "5"])
def test_unsatisfiable_empty_prefix_solves_once(
    conda_cli: CondaCLIFixture,
    monkeypatch: MonkeyPatch,
    mocker: MockerFixture,
    tmp_path: Path,
    max_attempts: str | None,
) -> None:
    """Retrying a new environment repeats the identical solve, so only solve once."""
    if max_attempts:
        monkeypatch.setenv("CONDA_LIBMAMBA_SOLVER_MAX_ATTEMPTS", max_attempts)
    spy = mocker.spy(Solver, "_solve_attempt")
    with pytest.raises(LibMambaUnsatisfiableError):
        conda_cli(
            "create",
            f"--prefix={tmp_path / 'env'}",
            "--dry-run",
            "--solver=libmamba",
            "--override-channels",
            "--channel=conda-forge",
            # available on all platforms (including win-arm64) but mutually exclusive
            "python=3.14",
            "python_abi=3.13",
        )
    assert spy.call_count == 1


def test_update_deps_reports_progress_once(
    tmp_path: Path, capsys: pytest.CaptureFixture, mocker: MockerFixture
) -> None:
    channel = tmp_path / "channel"
    packages = {
        f"{name}-1.0-0.tar.bz2": {
            "name": name,
            "version": "1.0",
            "build": "0",
            "build_number": 0,
            "depends": depends,
            "subdir": "noarch",
        }
        for name, depends in (("dep", []), ("app", ["dep"]))
    }
    for subdir, records in (("noarch", packages), (context.subdir, {})):
        (channel / subdir).mkdir(parents=True)
        (channel / subdir / "repodata.json").write_text(
            json.dumps({"info": {"subdir": subdir}, "packages": records})
        )
    prefix = tmp_path / "env"
    (prefix / "conda-meta").mkdir(parents=True)

    solve_spy = mocker.spy(Solver, "solve_final_state")
    notify_spy = mocker.spy(Solver, "_notify_conda_outdated")
    log_spy = mocker.spy(Solver, "_log_info")
    solver = Solver(prefix, channels=(channel.as_uri(),), specs_to_add=("app",))
    records = solver.solve_final_state(update_modifier=UpdateModifier.UPDATE_DEPS)

    assert {record.name for record in records} == {"app", "dep"}
    # The recursive --update-deps solve runs inside this one without its own output.
    assert solve_spy.call_count == 2
    assert notify_spy.call_count == 1
    assert log_spy.call_count == 1
    out = capsys.readouterr().out
    assert out.count("Collecting package metadata") == 1
    assert out.count("Solving environment") == 1
