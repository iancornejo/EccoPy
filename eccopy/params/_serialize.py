"""
Plain-dict and JSON round trips for EccoPy's parameter objects.

Every parameter dataclass (TextureParams, ClassificationParams,
VerticalParams) gets to_dict()/from_dict()/to_json()/from_json() from
_Serializable. from_dict() rejects unknown keys rather than ignoring them,
and goes through the class constructor, so its validation still runs.
"""

from __future__ import annotations

import json
from dataclasses import fields
from typing import Any, Mapping, Type, TypeVar, cast

import numpy as np

T = TypeVar("T", bound="_Serializable")


def _to_builtin(value: Any) -> Any:
    """numpy scalars and arrays to plain Python, so json can write them."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_to_builtin(v) for v in value]
    return value


class _Serializable:
    """Mixin for the parameter dataclasses."""

    def to_dict(self) -> dict:
        """Every field, as plain Python values (JSON-safe; ±inf is written
        as JSON's Infinity, which from_json reads back)."""
        return {f.name: _to_builtin(getattr(self, f.name)) for f in fields(cast(Any, self))}

    @classmethod
    def from_dict(cls: Type[T], d: Mapping[str, Any]) -> T:
        """Build from a dict of field values; missing fields keep their
        defaults, unknown keys raise ValueError."""
        known = {f.name for f in fields(cast(Any, cls))}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"Unknown {cls.__name__} field(s): {unknown}")
        return cls(**dict(d))

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_json(cls: Type[T], s: str) -> T:
        return cls.from_dict(json.loads(s))
