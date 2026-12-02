"""Check the isolation policy using synthetic path strings and temp files."""

import socket
import stat
from types import SimpleNamespace

import pytest


def test_guards_are_active_before_tests(isolation_active):
    assert isolation_active is True


@pytest.mark.parametrize("area", ["data", "results", "logs", "artifacts"])
@pytest.mark.parametrize("operation", [{}, {"listing": True}, {"writing": True}])
def test_historical_policy_is_lexical_only(
    tmp_path, isolation_policy_factory, isolation_violation, area, operation
):
    target = tmp_path / "synthetic_repository" / area / "synthetic_record.json"

    def forbidden_stat(*args, **kwargs):
        pytest.fail("A denied lexical path must never reach a filesystem probe.")

    policy = isolation_policy_factory(
        tmp_path / "synthetic_repository", metadata_probe=forbidden_stat
    )
    # The full guard must reject before its injected metadata probe is reached.
    with pytest.raises(isolation_violation):
        policy.check(target, **operation)


def test_safe_temporary_fixture_can_be_read_and_written(tmp_path):
    fixture = tmp_path / "synthetic_fixture.txt"
    fixture.write_text("SYNTHETIC TEST DATA ONLY", encoding="utf-8")
    assert fixture.read_text(encoding="utf-8") == "SYNTHETIC TEST DATA ONLY"


def test_repository_discovery_is_rejected_lexically(
    tmp_path, isolation_policy_factory, isolation_violation
):
    synthetic_root = tmp_path / "synthetic_repository"
    policy = isolation_policy_factory(synthetic_root)
    with pytest.raises(isolation_violation):
        policy.check_lexical(synthetic_root, listing=True)


def test_repository_writes_are_rejected_lexically(
    tmp_path, isolation_policy_factory, isolation_violation
):
    synthetic_root = tmp_path / "synthetic_repository"
    policy = isolation_policy_factory(synthetic_root)
    with pytest.raises(isolation_violation):
        policy.check_lexical(synthetic_root / "src" / "do_not_write.py", writing=True)


def test_similar_named_sibling_is_not_mistaken_for_history(
    tmp_path, isolation_policy_factory
):
    synthetic_root = tmp_path / "synthetic_repository"
    policy = isolation_policy_factory(synthetic_root)
    sibling = synthetic_root / "database_contract.py"
    assert policy.check_lexical(sibling) == policy.normalize(sibling)


def test_dns_is_denied_before_resolution(isolation_violation):
    with pytest.raises(isolation_violation, match="Network/DNS"):
        socket.getaddrinfo("synthetic.invalid", 443)


def test_parent_traversal_cannot_enter_history(
    tmp_path, isolation_policy_factory, isolation_violation
):
    synthetic_root = tmp_path / "synthetic_repository"
    policy = isolation_policy_factory(synthetic_root)
    with pytest.raises(isolation_violation):
        policy.check_lexical(synthetic_root / "data" / ".." / "safe.py")


def test_reparse_alias_is_denied_using_synthetic_metadata(
    tmp_path, isolation_policy_factory, isolation_violation
):
    synthetic_root = tmp_path / "synthetic_repository"
    alias = synthetic_root / "synthetic_link"

    def synthetic_probe(path):
        mode = stat.S_IFLNK if str(path).casefold() == str(alias).casefold() else stat.S_IFDIR
        return SimpleNamespace(st_mode=mode, st_file_attributes=0)

    policy = isolation_policy_factory(synthetic_root, metadata_probe=synthetic_probe)
    with pytest.raises(isolation_violation, match="Symlink/reparse"):
        policy.check(alias / "synthetic.json")
