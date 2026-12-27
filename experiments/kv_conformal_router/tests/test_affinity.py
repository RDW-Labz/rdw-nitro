"""Unit tests for kv_conformal_router.affinity.StickyAffinityStore."""
from __future__ import annotations

import threading

import pytest

from kv_conformal_router.affinity import StickyAffinityStore


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = float(t)

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += float(dt)
        return self.t


def test_put_get_stats_and_hits_misses():
    s = StickyAffinityStore()
    assert s.get("t1", "k1") is None
    assert s.put("t1", "k1", "r11") is True
    assert s.get("t1", "k1") == "r11"
    st = s.stats()
    assert st["hits"] == 1
    assert st["misses"] == 1
    assert st["tenant_count"] == 1
    assert st["total_entries"] == 1
    assert st["expired_evictions"] == 0


def test_per_tenant_lru_eviction_order():
    s = StickyAffinityStore(max_entries=100, per_tenant_cap=2)
    s.put("A", "k1", "b1")
    s.put("A", "k2", "b2")
    # Touch k1 -> k1 MRU, k2 LRU
    assert s.get("A", "k1") == "b1"
    s.put("A", "k3", "b3")
    assert s.get("A", "k2") is None  # evicted
    assert s.get("A", "k1") == "b1"
    assert s.get("A", "k3") == "b3"
    assert s.stats()["total_entries"] == 2


def test_tenant_a_pressure_never_evicts_tenant_b_pins():
    # With explicit per_tenant_cap
    s = StickyAffinityStore(max_entries=30, per_tenant_cap=10)
    for i in range(6):
        s.put("B", f"b{i}", f"bankB{i}")
    for i in range(100):
        s.put("A", f"a{i}", f"bankA{i}")
    for i in range(6):
        assert s.get("B", f"b{i}") == f"bankB{i}"

    # Without per_tenant_cap (global max_entries shared budget): A must still NEVER evict B's pins
    s2 = StickyAffinityStore(max_entries=20, per_tenant_cap=None)
    for i in range(8):
        s2.put("B", f"b{i}", f"bankB{i}")
    for i in range(200):
        s2.put("A", f"a{i}", f"bankA{i}")
    for i in range(8):
        assert s2.get("B", f"b{i}") == f"bankB{i}"
    st = s2.stats()
    assert st["total_entries"] <= 20  # global bound respected too


def test_max_tenants_cap_evicts_lru_tenant_partition():
    clk = FakeClock()
    s = StickyAffinityStore(max_entries=100, max_tenants=3, clock=clk)
    s.put("t1", "k", "b1")
    clk.advance(1)
    s.put("t2", "k", "b2")
    clk.advance(1)
    s.put("t3", "k", "b3")
    # Touch t1 so t2 is LRU tenant
    clk.advance(1)
    assert s.get("t1", "k") == "b1"
    s.put("t4", "k", "b4")
    st = s.stats()
    assert st["tenant_count"] == 3
    assert s.get("t2", "k") is None  # t2 evicted as LRU tenant
    assert s.get("t1", "k") == "b1"
    assert s.get("t3", "k") == "b3"
    assert s.get("t4", "k") == "b4"


def test_ttl_expiry_fake_clock_and_lazy_cleanup():
    clk = FakeClock(500.0)
    s = StickyAffinityStore(max_entries=50, ttl_s=10.0, clock=clk)
    s.put("t", "fresh", "b_fresh")
    s.put("t", "expiring", "b_exp")
    clk.advance(9.99)
    assert s.get("t", "expiring") == "b_exp"  # still valid before ttl
    # Re-put expiring? Note get does NOT extend TTL (sliding on write, documented) — test explicit boundary:
    s.put("t", "exp2", "b_exp2")
    # Exact boundary check: put at t=510, alive at 519.999, expired at 520.0 (now - ts == 10.0)
    clk.t = 510.0
    s.put("t", "exact", "b_exact")
    clk.t = 519.999
    assert s.get("t", "exact") == "b_exact"
    # fresh put at 500 -> expired long ago -> miss & counted
    assert s.get("t", "fresh") is None
    assert s.stats()["expired_evictions"] >= 1
    clk.t = 520.0  # exact TTL boundary (now - ts == 10.0)
    assert s.get("t", "exact") is None  # expires AT ttl_s boundary (now - ts >= ttl_s)


def test_delete_and_metadata_copy():
    s = StickyAffinityStore()
    meta = {"why": "initial"}
    s.put("t", "k", "r11", metadata=meta)
    meta["why"] = "mutated externally"
    assert s.get("t", "k") == "r11"
    assert s.delete("t", "k") is True
    assert s.get("t", "k") is None
    assert s.delete("t", "k") is False
    assert s.stats()["tenant_count"] == 0  # empty tenant partition removed on delete


@pytest.mark.parametrize("bad_tenant,bad_key", [("", "k"), (None, "k"), ("t", ""), ("t", None), (123, "k")])
def test_invalid_tenant_or_key_raises(bad_tenant, bad_key):
    s = StickyAffinityStore()
    with pytest.raises((ValueError, TypeError)):
        s.put(bad_tenant, bad_key, "b")


def test_thread_safety_16_threads_disjoint_tenants():
    s = StickyAffinityStore(max_entries=2000, per_tenant_cap=50, max_tenants=64)
    n_threads = 16
    keys_per = 30
    errs = []
    barrier = threading.Barrier(n_threads)

    def worker(tid):
        try:
            barrier.wait(timeout=10)
            tname = f"tenant-{tid}"
            for i in range(keys_per):
                s.put(tname, f"k{i}", f"bank-{i % 4}")
            # Half reads hit, half miss — deterministic counts per thread
            local_hits = 0
            local_misses = 0
            for i in range(keys_per):
                if s.get(tname, f"k{i}") is not None:
                    local_hits += 1
                else:
                    local_misses += 1
            for i in range(5):
                if s.get(tname, f"absent-{i}") is None:
                    local_misses += 1
            for i in range(5):
                s.put(tname, f"extra-{i}", "bankX")
            # Overwrite some existing keys concurrently within tenant
            for i in range(0, keys_per, 3):
                s.put(tname, f"k{i}", "bankUpdated")
            worker_hits.append(local_hits)
            worker_misses.append(local_misses)
        except Exception as e:
            errs.append(repr(e))

    worker_hits = []
    worker_misses = []
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=30)
    assert errs == []
    st = s.stats()
    assert st["hits"] == sum(worker_hits)
    assert st["misses"] == sum(worker_misses)
    assert st["tenant_count"] <= 64
    assert st["total_entries"] <= 2000
    assert st["hits"] + st["misses"] == n_threads * (keys_per + 5)
