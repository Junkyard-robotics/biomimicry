"""Shared vocabulary of every project file: provenance, confidence, status, quantities.

Rules (invariants V1, V2, V13):

* every quantity carries a provenance and a confidence; an unknown value is
  ``None`` with confidence ``None``, never 0;
* a value fused from several inputs takes the weakest provenance among them;
* a step or gate always reports one of the five status values.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1.0"


class Provenance(StrEnum):
    observed = "observed"  # from filmed video
    inferred = "inferred"  # fitted or lifted from observed data
    synthetic = "synthetic"  # from AI-generated, rendered or template data
    measured = "measured"  # by hand or instrument
    designed = "designed"  # a design choice, not evidence
    simulated = "simulated"  # output of a simulation


#: Evidence strength, strongest first. ``designed`` is a choice, so it is the weakest evidence.
_STRENGTH = {
    Provenance.measured: 5,
    Provenance.observed: 4,
    Provenance.inferred: 3,
    Provenance.simulated: 2,
    Provenance.synthetic: 1,
    Provenance.designed: 0,
}
#: Stable integer codes used in array files.
PROVENANCE_CODES = {p.value: i for i, p in enumerate(Provenance)}


def weakest(*items: Provenance | str) -> Provenance:
    """The weakest provenance among the inputs (V2). At least one input is required."""
    values = [Provenance(i) for i in items]
    if not values:
        raise ValueError("weakest() needs at least one provenance")
    return min(values, key=_STRENGTH.__getitem__)


def derived(*items: Provenance | str) -> Provenance:
    """Provenance of a value computed from the inputs: never stronger than ``inferred``."""
    return weakest(Provenance.inferred, *items)


class Status(StrEnum):
    ok = "ok"
    failed_validation = "failed_validation"
    missing_data = "missing_data"
    not_run = "not_run"
    not_available = "not_available"


class Origin(StrEnum):
    filmed = "filmed"
    ai_generated = "ai_generated"
    rendered = "rendered"  # computer-rendered synthetic ground truth

    @property
    def provenance(self) -> Provenance:
        return Provenance.observed if self is Origin.filmed else Provenance.synthetic


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=True)


class Q(Model):
    """A quantity: value, unit, where it comes from and how far to trust it."""

    value: float | list[float] | None
    unit: str | None = None
    provenance: Provenance
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    inputs: list[str] = Field(default_factory=list, description="Views or files that contributed")
    spread: float | None = Field(default=None, description="1-sigma spread, same unit as value")
    note: str | None = None

    @model_validator(mode="after")
    def _known_values_have_confidence(self) -> Q:
        if self.value is None and self.confidence is not None:
            raise ValueError("an unknown value has no confidence")
        if self.value is not None and self.confidence is None:
            raise ValueError("a known value needs a confidence (V1)")
        return self


def q(
    value: Any,
    unit: str | None,
    provenance: Provenance | str,
    confidence: float | None,
    *,
    inputs: list[str] | None = None,
    spread: float | None = None,
    note: str | None = None,
    digits: int = 6,
) -> Q:
    """Build a quantity with rounded numbers."""
    if value is not None:
        if hasattr(value, "tolist"):
            value = value.tolist()
        value = (
            [round(float(v), digits) for v in value]
            if isinstance(value, list | tuple)
            else round(float(value), digits)
        )
        confidence = round(min(1.0, max(0.0, float(confidence))), 3)
    else:
        confidence = None
    return Q(
        value=value,
        unit=unit,
        provenance=Provenance(provenance),
        confidence=confidence,
        inputs=sorted(inputs or []),
        spread=None if spread is None else round(float(spread), digits),
        note=note,
    )


class Meta(Model):
    """Carried by every project file (V3)."""

    schema_version: str = SCHEMA_VERSION
    kind: str
    step: str
    input_hash: str
    inputs: dict[str, str] = Field(default_factory=dict, description="Input file -> sha256")
    tools: dict[str, str] = Field(default_factory=dict)


class Gate(Model):
    id: str
    title: str
    status: Status
    blocking: bool = False
    value: float | str | None = None
    threshold: float | str | None = None
    unit: str | None = None
    detail: str | None = None
