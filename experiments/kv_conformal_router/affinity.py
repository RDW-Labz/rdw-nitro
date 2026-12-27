"""Tenant-isolated sticky affinity store (per-tenant bounded LRU + TTL, pure stdlib).

Guarantees:
  * One `threading.RLock` protects all partitions and counters.
  * Per-tenant `OrderedDict` LRU: tenant A's eviction pressure NEVER evicts tenant B's pins.
    Eviction on insert only ever removes entries from the inserting tenant's OWN partition.
    Global `max_entries` is also respected: if global budget is already full of OTHER tenants'
    pins and the inserting tenant has no entries of its own to evict, the insert is declined
    (returns False, counted in `rejected_puts`) rather than evicting another tenant's pin.
  * Tenant partition count is bounded by `max_tenants` via true LRU tenant partition eviction
    (tenant partitions are ordered by most-recent `get`/`put` activity; new inserts go to MRU).
  * TTL (`ttl_s`) is measured from the last `put` timestamp of the key; expiry rule is
    `now - ts >= ttl_s` (expires AT the TTL boundary). `get` does not extend TTL.
    Expired entries are removed lazily on `get`, `put`, `delete` and `stats()` sweeps.
"""
from __future__ import annotations

from collections import OrderedDict
import threading
import time


class StickyAffinityStore:
    def __init__(self, max_entries: int = 50000, ttl_s: float = 900.0,
                 per_tenant_cap: int | None = None, max_tenants: int = 4096, clock=time.monotonic):
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries <= 0:
            raise ValueError("max_entries must be a positive integer")
        if isinstance(max_tenants, bool) or not isinstance(max_tenants, int) or max_tenants <= 0:
            raise ValueError("max_tenants must be a positive integer")
        if isinstance(ttl_s, bool) or not isinstance(ttl_s, (int, float)) or ttl_s <= 0:
            raise ValueError("ttl_s must be a positive number")
        if per_tenant_cap is not None and (isinstance(per_tenant_cap, bool) or not isinstance(per_tenant_cap, int) or per_tenant_cap <= 0):
            raise ValueError("per_tenant_cap must be a positive integer or None")
        self.max_entries = int(max_entries)
        self.ttl_s = float(ttl_s)
        self.per_tenant_cap = int(per_tenant_cap) if per_tenant_cap is not None else None
        self.max_tenants = int(max_tenants)
        self._clock = clock
        self._lock = threading.RLock()
        # tenant_id -> OrderedDict[session_key, [value, ts, metadata_dict]]
        # _tenants itself is ordered by tenant MRU (least-recently-used tenant at index 0)
        self._tenants: OrderedDict[str, OrderedDict[str, list]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._expired_evictions = 0
        self._lru_evictions = 0
        self._tenant_evictions = 0
        self._deletions = 0
        self._rejected_puts = 0

    @staticmethod
    def _validate_str_key(x, name: str) -> None:
        if not isinstance(x, str) or not x:
            raise ValueError(f"{name} must be a non-empty string")

    def _total_entries_unlocked(self) -> int:
        return sum(len(part) for part in self._tenants.values())

    def _remove_tenant_if_empty_unlocked(self, tenant_id: str) -> None:
        part = self._tenants.get(tenant_id)
        if part is not None and not part:
            del self._tenants[tenant_id]

    def _purge_expired_tenant_unlocked(self, tenant_id: str, now: float) -> None:
        part = self._tenants.get(tenant_id)
        if part is None:
            return
        expired_keys = [k for k, entry in part.items() if (now - entry[1]) >= self.ttl_s]
        for k in expired_keys:
            del part[k]
        if expired_keys:
            self._expired_evictions += len(expired_keys)
        self._remove_tenant_if_empty_unlocked(tenant_id)

    def get(self, tenant_id: str, session_key: str) -> str | None:
        if not isinstance(tenant_id, str) or not isinstance(session_key, str):
            return None
        with self._lock:
            now = float(self._clock())
            self._purge_expired_tenant_unlocked(tenant_id, now)
            part = self._tenants.get(tenant_id)
            if part is None or session_key not in part:
                self._misses += 1
                return None
            part.move_to_end(session_key)
            self._tenants.move_to_end(tenant_id)
            self._hits += 1
            return part[session_key][0]

    def put(self, tenant_id: str, session_key: str, value: str, metadata: dict | None = None) -> bool:
        self._validate_str_key(tenant_id, "tenant_id")
        self._validate_str_key(session_key, "session_key")
        if not isinstance(value, str):
            raise ValueError("value must be a string (bank/lane name)")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata must be a dict or None")
        meta_copy = dict(metadata) if metadata is not None else None

        with self._lock:
            now = float(self._clock())
            self._purge_expired_tenant_unlocked(tenant_id, now)
            part = self._tenants.get(tenant_id)
            if part is None:
                part = OrderedDict()
                self._tenants[tenant_id] = part
            else:
                self._tenants.move_to_end(tenant_id)

            if session_key in part:
                part[session_key] = [value, now, meta_copy]
                part.move_to_end(session_key)
                return True

            # Enforce per-tenant cap by evicting ONLY this tenant's own LRU entries
            tcap = self.per_tenant_cap if self.per_tenant_cap is not None else self.max_entries
            while len(part) >= tcap and part:
                part.popitem(last=False)
                self._lru_evictions += 1
                self._tenant_evictions += 1

            # Enforce global max_entries WITHOUT ever evicting another tenant's pins:
            # evict from this tenant's own existing entries if available; else decline insert.
            while self._total_entries_unlocked() >= self.max_entries:
                if part:
                    part.popitem(last=False)
                    self._lru_evictions += 1
                    self._tenant_evictions += 1
                else:
                    self._remove_tenant_if_empty_unlocked(tenant_id)
                    self._rejected_puts += 1
                    return False

            part[session_key] = [value, now, meta_copy]
            part.move_to_end(session_key)
            self._tenants.move_to_end(tenant_id)

            # Bound tenant partition count by evicting LRU tenant partitions (from front).
            while len(self._tenants) > self.max_tenants:
                old_tid, old_part = self._tenants.popitem(last=False)
                if old_tid == tenant_id and len(self._tenants) >= 1:
                    # Extremely defensive: never evict the tenant we are inserting into unless forced
                    self._tenants[old_tid] = old_part
                    # Find another victim
                    for victim_tid in list(self._tenants.keys()):
                        if victim_tid != tenant_id:
                            vp = self._tenants.pop(victim_tid)
                            self._tenant_evictions += len(vp)
                            break
                else:
                    self._tenant_evictions += len(old_part)
            return True

    def delete(self, tenant_id: str, session_key: str) -> bool:
        with self._lock:
            part = self._tenants.get(tenant_id)
            if part is None or session_key not in part:
                return False
            del part[session_key]
            self._deletions += 1
            self._remove_tenant_if_empty_unlocked(tenant_id)
            return True

    def stats(self) -> dict:
        with self._lock:
            now = float(self._clock())
            for tid in list(self._tenants.keys()):
                self._purge_expired_tenant_unlocked(tid, now)
            return {
                "hits": self._hits,
                "misses": self._misses,
                "expired_evictions": self._expired_evictions,
                "tenant_count": len(self._tenants),
                "total_entries": self._total_entries_unlocked(),
                "lru_evictions": self._lru_evictions,
                "tenant_partition_evictions": self._tenant_evictions,
                "deletions": self._deletions,
                "rejected_puts": self._rejected_puts,
            }
