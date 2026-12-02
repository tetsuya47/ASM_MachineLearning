"""Synthetic-only Phase 1 tests with guards active before collection.

This prevents accidental Python-level data/network access. It is not an OS
security boundary for hostile native code; only reviewed unit/contract tests
may run, with third-party pytest plugin autoload disabled.
"""

from __future__ import annotations

import builtins
import functools
import glob
import io
import os
from pathlib import Path, PurePath
import socket
import stat
import sys
from typing import Any, Callable

import pytest


_ORIGINAL_LSTAT = os.lstat
_ORIGINAL_GETCWD = os.getcwd
_REPOSITORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TESTS_ROOT = os.path.join(_REPOSITORY, "tests")
_INSTALLED = False


class IsolationViolation(PermissionError):
    """A reviewed synthetic test attempted an operation outside its scope."""


class PathPolicy:
    """Check paths lexically before checking safe ancestors for aliases."""

    def __init__(
        self,
        repository: str | os.PathLike[str],
        *,
        metadata_probe: Callable[..., Any] = _ORIGINAL_LSTAT,
    ) -> None:
        self.repository = self.normalize(repository)
        self._metadata_probe = metadata_probe
        self.protected = tuple(
            os.path.join(self.repository, name)
            for name in ("data", "results", "logs", "artifacts")
        )

    @staticmethod
    def normalize(path: str | bytes | os.PathLike[str] | None) -> str:
        value = _ORIGINAL_GETCWD() if path is None else os.fsdecode(path)
        if os.name == "nt":
            value = value.replace("/", "\\")
            if value.startswith("\\\\?\\") and not value[4:].upper().startswith("UNC\\"):
                value = value[4:]
            if value.startswith("\\\\"):
                raise IsolationViolation("Network/device filesystem paths are disabled.")
            drive, remainder = os.path.splitdrive(value)
            if ":" in remainder or any("~" in part for part in remainder.split("\\")):
                raise IsolationViolation("Alternate streams and short-path aliases are disabled.")
            value = drive + "\\".join(part.rstrip(" .") if part not in (".", "..") else part for part in remainder.split("\\"))
        return os.path.normcase(os.path.abspath(value))

    @staticmethod
    def is_within(path: str, directory: str) -> bool:
        return path == directory or path.startswith(directory + os.sep)

    def check_lexical(
        self,
        path: str | bytes | os.PathLike[str] | None,
        *,
        listing: bool = False,
        writing: bool = False,
    ) -> str:
        """No filesystem calls occur here, including for forbidden paths."""
        normalized = self.normalize(path)
        # Also reject paths that enter history before a later ".." segment.
        # Audit hooks cannot rewrite a raw path handed to lower-level I/O.
        raw = _ORIGINAL_GETCWD() if path is None else os.fsdecode(path)
        absolute_raw = raw if os.path.isabs(raw) else os.path.join(_ORIGINAL_GETCWD(), raw)
        raw_parts = PurePath(absolute_raw).parts
        candidates = [normalized] + [
            self.normalize(os.path.join(*raw_parts[:index]))
            for index in range(1, len(raw_parts) + 1)
        ]
        if any(
            self.is_within(candidate, area)
            for candidate in candidates
            for area in self.protected
        ):
            raise IsolationViolation("Historical data/result access is disabled in tests.")
        if listing and normalized == self.repository:
            raise IsolationViolation("Repository-root discovery is disabled in tests.")
        if writing and self.is_within(normalized, self.repository):
            raise IsolationViolation("Tests may write temporary fixtures only, outside the repository.")
        return normalized

    def check(
        self,
        path: str | bytes | os.PathLike[str] | None,
        *,
        listing: bool = False,
        writing: bool = False,
    ) -> str:
        normalized = self.check_lexical(path, listing=listing, writing=writing)
        parts = PurePath(normalized).parts
        for index in range(1, len(parts) + 1):
            candidate = os.path.join(*parts[:index])
            try:
                metadata = self._metadata_probe(candidate)
            except FileNotFoundError:
                break
            if stat.S_ISLNK(metadata.st_mode) or (
                getattr(metadata, "st_file_attributes", 0)
                & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
            ):
                raise IsolationViolation("Symlink/reparse paths are disabled in tests.")
        return normalized


_POLICY = PathPolicy(_REPOSITORY)


def _deny_network(*args: Any, **kwargs: Any) -> None:
    raise IsolationViolation("Network/DNS access is disabled in synthetic tests.")


def _deny_recursive(*args: Any, **kwargs: Any) -> None:
    raise IsolationViolation("Recursive filesystem discovery is disabled in tests.")


def _is_write_mode(mode: Any, flags: Any = 0) -> bool:
    if isinstance(mode, str) and any(character in mode for character in "wax+"):
        return True
    return isinstance(flags, int) and bool(
        flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
    )


def _audit(event: str, args: tuple[Any, ...]) -> None:
    if event.startswith("socket.") or event in {"subprocess.Popen", "os.system"}:
        raise IsolationViolation("Network and subprocess execution are disabled in tests.")
    if event in {"os.symlink", "os.link"}:
        raise IsolationViolation("Filesystem aliases are disabled in tests.")
    if event == "open":
        if not isinstance(args[0], int):
            _POLICY.check(args[0], writing=_is_write_mode(args[1], args[2]))
    elif event in {"os.listdir", "os.scandir"}:
        if isinstance(args[0], int):
            raise IsolationViolation("Directory file-descriptor discovery is disabled.")
        _POLICY.check(args[0], listing=True)
    elif event in {"os.walk", "os.fwalk", "pathlib.Path.rglob"}:
        _deny_recursive()
    elif event in {"pathlib.Path.glob", "glob.glob", "glob.glob/2"}:
        if any("**" in str(argument) for argument in args[:2]):
            _deny_recursive()
        _POLICY.check(args[0], listing=event == "pathlib.Path.glob")
    elif event in {"os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.utime", "os.truncate"}:
        _POLICY.check(args[0], writing=True)
    elif event in {"os.rename", "shutil.copyfile", "shutil.copymode", "shutil.copystat"}:
        _POLICY.check(args[0], writing=event == "os.rename")
        _POLICY.check(args[1], writing=True)
    elif event == "os.chdir":
        _POLICY.check(args[0])


def _guard_first_path(
    function: Callable[..., Any], *, listing: bool = False
) -> Callable[..., Any]:
    @functools.wraps(function)
    def guarded(path: Any = None, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("dir_fd") is not None:
            raise IsolationViolation("Directory-relative descriptor operations are disabled.")
        if isinstance(path, int):
            if listing:
                raise IsolationViolation("Directory descriptor discovery is disabled.")
            return function(path, *args, **kwargs)
        checked = _POLICY.check(path, listing=listing)
        return function(checked, *args, **kwargs)

    return guarded


def _guard_open(function: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(function)
    def guarded(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        checked = file if isinstance(file, int) else _POLICY.check(file, writing=_is_write_mode(mode))
        return function(checked, mode, *args, **kwargs)

    return guarded


def _guard_glob(function: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(function)
    def guarded(pathname: Any, *args: Any, **kwargs: Any) -> Any:
        if "**" in os.fsdecode(pathname) or kwargs.get("recursive"):
            _deny_recursive()
        if kwargs.get("root_dir") is not None or kwargs.get("dir_fd") is not None:
            raise IsolationViolation("Indirect glob roots are disabled in tests.")
        return function(_POLICY.check(pathname), *args, **kwargs)

    return guarded


def _guard_path_glob(function: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(function)
    def guarded(path: Path, pattern: str, *args: Any, **kwargs: Any) -> Any:
        if "**" in pattern:
            _deny_recursive()
        return function(Path(_POLICY.check(path, listing=True)), pattern, *args, **kwargs)

    return guarded


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """Fail closed on broad invocations; install protection before collection."""
    global _INSTALLED
    if _INSTALLED:
        return
    if os.environ.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD") != "1":
        raise pytest.UsageError("Set PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 before starting pytest.")
    if config.pluginmanager.hasplugin("cacheprovider"):
        raise pytest.UsageError("Use -p no:cacheprovider for the synthetic-only test run.")
    if config.pluginmanager.hasplugin("logging"):
        raise pytest.UsageError("Use -p no:logging -p no:cacheprovider for the synthetic-only test run.")
    if config.getoption("capture") not in {"sys", "no"}:
        raise pytest.UsageError("Use --capture=sys to avoid filesystem/device capture.")
    if _POLICY.normalize(config.rootpath) != _POLICY.normalize(_TESTS_ROOT):
        raise pytest.UsageError("Use --rootdir=tests --confcutdir=tests with explicit Phase 1 test paths.")
    for argument in config.args:
        path = _POLICY.normalize(str(argument).split("::", 1)[0])
        if not _POLICY.is_within(path, _POLICY.normalize(_TESTS_ROOT)):
            raise pytest.UsageError("Only explicit paths within tests/ may be collected.")
        _POLICY.check(path)
    sys.dont_write_bytecode = True
    sys.addaudithook(_audit)
    for name in ("stat", "lstat", "access", "readlink", "chdir", "open"):
        if hasattr(os, name):
            setattr(os, name, _guard_first_path(getattr(os, name)))
    for name in ("listdir", "scandir"):
        setattr(os, name, _guard_first_path(getattr(os, name), listing=True))
    os.walk = _deny_recursive
    if hasattr(os, "fwalk"):
        os.fwalk = _deny_recursive
    builtins.open = _guard_open(builtins.open)
    io.open = _guard_open(io.open)
    os.path.realpath = _guard_first_path(os.path.realpath)
    glob.glob = _guard_glob(glob.glob)
    glob.iglob = _guard_glob(glob.iglob)
    Path.glob = _guard_path_glob(Path.glob)
    Path.rglob = _deny_recursive
    for name in ("create_connection", "getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr", "getnameinfo"):
        setattr(socket, name, _deny_network)
    _INSTALLED = True


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    checked = _POLICY.check(collection_path)
    if not _POLICY.is_within(checked, _POLICY.normalize(_TESTS_ROOT)):
        return True
    return None


@pytest.fixture(scope="session")
def isolation_policy_factory() -> type[PathPolicy]:
    """Build policies for disposable synthetic trees, never historical paths."""
    return PathPolicy


@pytest.fixture(scope="session")
def isolation_violation() -> type[IsolationViolation]:
    return IsolationViolation


@pytest.fixture(scope="session")
def isolation_active() -> bool:
    return _INSTALLED
