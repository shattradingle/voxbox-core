"""Tests for the durable SQLite idempotency ledger."""
from __future__ import annotations

from voxbox_core.protocol.idempotency import PersistentIdempotencyLedger


def test_records_once_and_detects_replay(tmp_path):
    now = [1000.0]
    ledger = PersistentIdempotencyLedger(tmp_path / "idem.sqlite3", ttl_s=100.0, clock=lambda: now[0])
    assert ledger.check_and_record("m1") is False
    assert ledger.check_and_record("m1") is True
    assert ledger.check_and_record("m2") is False
    ledger.close()


def test_survives_reopen_and_ttl_expiry(tmp_path):
    now = [1000.0]
    path = tmp_path / "idem.sqlite3"
    ledger = PersistentIdempotencyLedger(path, ttl_s=100.0, clock=lambda: now[0])
    assert ledger.check_and_record("m1") is False
    ledger.close()

    reopened = PersistentIdempotencyLedger(path, ttl_s=100.0, clock=lambda: now[0])
    assert reopened.check_and_record("m1") is True
    now[0] += 101.0
    assert reopened.check_and_record("m1") is False
    reopened.close()


def test_bounded_size_evicts_oldest(tmp_path):
    now = [0.0]
    ledger = PersistentIdempotencyLedger(
        tmp_path / "idem.sqlite3", max_entries=2, ttl_s=10_000.0, clock=lambda: now[0]
    )
    for idx in range(4):
        now[0] = float(idx)
        assert ledger.check_and_record(f"m{idx}") is False
    assert ledger.check_and_record("m3") is True
    assert ledger.check_and_record("m0") is False
    ledger.close()
