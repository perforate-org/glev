"""Canonical slot tag schema shared by training, export and the runtime contract.

Tag id layout: 0 is `O`; every slot type contributes a `B-<slot>` and `I-<slot>` pair, in the
order of `SLOT_TYPES`. `TAG_NAMES` is written into the weight pack so clients never guess it.
"""
SLOT_TYPES = ["anchor", "hops", "concept", "depth", "team", "topic"]
TAG_NAMES = ["O"] + [f"{prefix}-{slot}" for slot in SLOT_TYPES for prefix in ("B", "I")]
assert len(TAG_NAMES) == 13
