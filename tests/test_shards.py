# Copyright (C) 2022 Anaconda, Inc
# Copyright (C) 2023 conda
# SPDX-License-Identifier: BSD-3-Clause
"""
Tests for sharded repodata integration with LibMambaIndexHelper.

Conda's own tests exercise the solver and shards code; just verify that we call
it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import msgpack
import pytest
from conda._private.shards.shards import ShardLike
from conda._private.zstd import compress
from conda.base.context import reset_context
from conda.gateways.logging import initialize_logging
from conda.gateways.shards import build_repodata_subset
from conda.models.channel import Channel

from conda_libmamba_solver.index import LibMambaIndexHelper
from conda_libmamba_solver.solver import LibMambaSolver
from conda_libmamba_solver.state import SolverInputState

if TYPE_CHECKING:
    import os

    from conda.testing.fixtures import HttpTestServerFixture
    from pytest import MonkeyPatch
    from pytest_mock import MockerFixture


initialize_logging()
DATA = Path(__file__).parent / "data"


def test_libmamba_index_helper_uses_build_repodata_subset(
    monkeypatch: MonkeyPatch, tmp_path: Path
):
    """
    Test that LibMambaIndexHelper calls build_repodata_subset when both
    in_state and build_repodata_subset are provided.
    """
    monkeypatch.setenv("CONDA_PKGS_DIRS", str(tmp_path))
    reset_context()

    prefix = tmp_path / "prefix"
    prefix.mkdir()

    in_state = SolverInputState(prefix=str(prefix), requested=["test-package"])

    # Read the test repodata to create realistic shard data
    repodata_path = DATA / "mamba_repo" / "noarch" / "repodata.json"
    with open(repodata_path) as f:
        repodata = json.load(f)

    # Create mock build_repodata_subset that returns a subset of packages
    # The return value should be a dict mapping channel URLs to ShardLike objects
    # (which wrap repodata and provide an iter_records() interface)
    mock_build_repodata_subset = MagicMock()
    channel_url = f"file://{DATA / 'mamba_repo'}/noarch"
    # ShardLike's base_url is derived from the url parameter
    shardlike = ShardLike(repodata, url=channel_url + "/")
    mock_build_repodata_subset.return_value = {channel_url: shardlike}

    # Create LibMambaIndexHelper with the mock
    libmamba_index = LibMambaIndexHelper(
        channels=[Channel(str(DATA / "mamba_repo"))],
        subdirs=("noarch",),
        in_state=in_state,
        build_repodata_subset=mock_build_repodata_subset,
    )

    # Verify that build_repodata_subset was called
    assert mock_build_repodata_subset.called, "build_repodata_subset should have been called"

    # Verify the call was made with the correct arguments
    call_args = mock_build_repodata_subset.call_args
    assert call_args is not None

    root_packages, urls_to_channel = call_args[0]

    # root_packages should include installed and requested packages
    assert "test-package" in root_packages
    # urls_to_channel should be a dict mapping URLs to Channel objects
    assert isinstance(urls_to_channel, dict)
    assert len(urls_to_channel) > 0

    # The index should have been created successfully
    assert libmamba_index.db.repo_count() >= 1


def test_libmamba_index_helper_skips_build_repodata_subset_when_no_state(
    monkeypatch: MonkeyPatch, tmp_path: os.PathLike
):
    """
    Test that LibMambaIndexHelper does not call build_repodata_subset
    when in_state is None, even if build_repodata_subset is provided.

    This verifies that the shards path is only taken when both conditions are met.
    """
    monkeypatch.setenv("CONDA_PKGS_DIRS", str(tmp_path))
    reset_context()

    # Create mock for build_repodata_subset
    mock_build_repodata_subset = MagicMock()

    # Create LibMambaIndexHelper WITHOUT in_state (default None)
    libmamba_index = LibMambaIndexHelper(
        channels=[Channel(str(DATA / "mamba_repo"))],
        subdirs=("noarch",),
        in_state=None,
        build_repodata_subset=mock_build_repodata_subset,
    )

    # Verify that build_repodata_subset was NOT called
    assert not mock_build_repodata_subset.called

    # The index should still be created successfully via the standard path
    assert libmamba_index.db.repo_count() >= 1


def test_libmamba_index_helper_falls_back_when_build_repodata_subset_returns_none(
    monkeypatch: MonkeyPatch, tmp_path: os.PathLike
):
    """
    Test that LibMambaIndexHelper falls back to standard repodata.json loading
    when build_repodata_subset returns None.

    This allows for graceful fallback in case shards are not available.
    """
    monkeypatch.setenv("CONDA_PKGS_DIRS", str(tmp_path))
    reset_context()

    # Create a temporary prefix for the solver state
    prefix = Path(tmp_path) / "prefix"
    prefix.mkdir()

    # Create a SolverInputState with some requested packages
    in_state = SolverInputState(prefix=str(prefix), requested=["test-package"])

    # Create mock build_repodata_subset that returns None to trigger fallback
    mock_build_repodata_subset = MagicMock(return_value=None)

    # Create LibMambaIndexHelper with the mock
    libmamba_index = LibMambaIndexHelper(
        channels=[Channel(str(DATA / "mamba_repo"))],
        subdirs=("noarch",),
        in_state=in_state,
        build_repodata_subset=mock_build_repodata_subset,
    )

    # Verify that build_repodata_subset was called
    assert mock_build_repodata_subset.called

    # The index should still have been created successfully via fallback
    assert libmamba_index.db.repo_count() >= 1


@pytest.mark.parametrize("blocked", [False, True], ids=["available", "blocked"])
def test_notify_conda_outdated_with_shards(
    http_test_server: HttpTestServerFixture,
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    mocker: MockerFixture,
    capsys: pytest.CaptureFixture,
    blocked: bool,
) -> None:
    """
    The solve doesn't need conda, but the outdated conda check does. Its dependencies stay
    unloaded, and a channel that doesn't serve conda's shard must not break the solve.
    """
    noarch = http_test_server.directory / "noarch"
    noarch.mkdir()
    digests = {}
    for name, depends in (("app", []), ("conda", ["dependency"]), ("dependency", [])):
        record = {
            "name": name,
            "version": "99.0.0",
            "build": "0",
            "build_number": 0,
            "depends": depends,
            "subdir": "noarch",
        }
        shard = compress(msgpack.packb({"packages.conda": {f"{name}-99.0.0-0.conda": record}}))
        digests[name] = hashlib.sha256(shard).digest()
        if not (blocked and name == "conda"):
            (noarch / f"{digests[name].hex()}.msgpack.zst").write_bytes(shard)
    shards_index = {
        "info": {"subdir": "noarch", "base_url": "", "shards_base_url": ""},
        "version": 1,
        "shards": digests,
    }
    (noarch / "repodata_shards.msgpack.zst").write_bytes(compress(msgpack.packb(shards_index)))

    current_conda = SimpleNamespace(channel=Channel(http_test_server.url))
    monkeypatch.setattr(
        "conda_libmamba_solver.solver.PrefixData",
        lambda _: SimpleNamespace(get={"conda": current_conda}.get, is_frozen=lambda: False),
    )
    monkeypatch.setenv("CONDA_NOTIFY_OUTDATED_CONDA", "true")
    monkeypatch.setenv("CONDA_QUIET", "false")
    monkeypatch.setenv("CONDA_PKGS_DIRS", str(tmp_path / "pkgs"))
    reset_context()

    notify_spy = mocker.spy(LibMambaSolver, "_notify_conda_outdated")
    solver = LibMambaSolver(
        tmp_path / "env",
        channels=[http_test_server.url],
        specs_to_add=("app",),
        build_repodata_subset=build_repodata_subset,
    )

    assert [record.name for record in solver.solve_final_state()] == ["app"]
    assert ("latest version: 99.0.0" in capsys.readouterr().err) is not blocked
    index = notify_spy.call_args.args[2]
    assert not index.search("dependency")
