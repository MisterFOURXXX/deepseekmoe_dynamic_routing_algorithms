"""Backward-compatible DynamicCache helpers for the original baseline model.

The original DeepSeekMoE baseline (in ``source/deepseek_baseline``) uses the
older Transformers ``DynamicCache`` API (``seen_tokens``, ``get_usable_length``,
``get_max_length``, ``from_legacy_cache``, ``to_legacy_cache``).  Newer
Transformers releases renamed or removed some of these helpers.  This module
installs thin shims only when a method/property is missing so the unmodified
baseline model can run on both old and new Transformers versions.
"""
from __future__ import annotations

_SHIMS_INSTALLED = False


def install_cache_compat() -> bool:
    """Install missing DynamicCache shims (idempotent)."""
    global _SHIMS_INSTALLED
    if _SHIMS_INSTALLED:
        return True
    try:
        from transformers.cache_utils import DynamicCache
    except Exception:
        return False

    if not hasattr(DynamicCache, "seen_tokens"):
        DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())

    if not hasattr(DynamicCache, "get_max_length"):
        DynamicCache.get_max_length = lambda self: None

    if not hasattr(DynamicCache, "get_usable_length"):
        def _get_usable_length(self, new_seq_length, layer_idx=0):
            max_length = self.get_max_length()
            previous = self.get_seq_length(layer_idx)
            if max_length is not None and previous + new_seq_length > max_length:
                return max_length - new_seq_length
            return previous

        DynamicCache.get_usable_length = _get_usable_length

    if not hasattr(DynamicCache, "from_legacy_cache"):
        @classmethod
        def _from_legacy_cache(cls, past_key_values=None):
            cache = cls()
            if past_key_values is None:
                return cache
            for layer_idx, layer_past in enumerate(past_key_values):
                if layer_past is None:
                    continue
                key_states, value_states = layer_past[0], layer_past[1]
                cache.update(key_states, value_states, layer_idx, {})
            return cache

        DynamicCache.from_legacy_cache = _from_legacy_cache

    if not hasattr(DynamicCache, "to_legacy_cache"):
        def _to_legacy_cache(self):
            key_cache = getattr(self, "key_cache", None)
            value_cache = getattr(self, "value_cache", None)
            if key_cache is None or value_cache is None:
                return ()
            return tuple(
                (key_cache[i], value_cache[i])
                for i in range(len(key_cache))
                if key_cache[i] is not None
            )

        DynamicCache.to_legacy_cache = _to_legacy_cache

    _SHIMS_INSTALLED = True
    return True


install_cache_compat()

__all__ = ["install_cache_compat"]
