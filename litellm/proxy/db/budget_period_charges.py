"""Keeps a key, user, or team charge recorded inside a budget period out of the period after it.

A charge names the period it was recorded in only when the proxy recorded it strictly before the boundary auth saw
for that entity, so a stale cached boundary or a charge recorded after the boundary never names an old period. The
commit still increments the full amount, then takes the named part back in the same transaction only when the row
has since moved past that boundary, the boundary is already in the past, and no rollover would have carried that spend.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import chain, groupby
from math import fsum, isfinite
from types import MappingProxyType
from typing import Final, Protocol

from pydantic import TypeAdapter, ValidationError
from typing_extensions import LiteralString

from litellm.proxy._types import (
    BudgetPeriodCharge,
    BudgetPeriodField,
    DBSpendUpdateTransactions,
    Litellm_EntityType,
    SpendUpdateQueueItem,
)

_REVERSAL_WHERE: Final = " AND budget_reset_at > $3::timestamp"
_SPEND_REVERSAL: Final = " SET spend = spend - $2::text::double precision WHERE "


@dataclass(frozen=True, slots=True)
class PeriodEntity:
    field: BudgetPeriodField
    table: str
    entity_type: Litellm_EntityType
    ledger_entity: str
    auth_boundary_key: str
    reversal_sql: LiteralString


PERIOD_ENTITIES: Final = (
    PeriodEntity(
        "key_list_transactions",
        "LiteLLM_VerificationToken",
        Litellm_EntityType.KEY,
        "api_key",
        "user_api_key_budget_reset_at",
        'UPDATE "LiteLLM_VerificationToken"' + _SPEND_REVERSAL + "token = $1" + _REVERSAL_WHERE,
    ),
    PeriodEntity(
        "user_list_transactions",
        "LiteLLM_UserTable",
        Litellm_EntityType.USER,
        "user",
        "user_api_key_user_budget_reset_at",
        'UPDATE "LiteLLM_UserTable"'
        + _SPEND_REVERSAL
        + "user_id = $1 AND rollover_max_budget IS NULL"
        + _REVERSAL_WHERE,
    ),
    PeriodEntity(
        "team_list_transactions",
        "LiteLLM_TeamTable",
        Litellm_EntityType.TEAM,
        "team_id",
        "user_api_key_team_budget_reset_at",
        'UPDATE "LiteLLM_TeamTable"' + _SPEND_REVERSAL + "team_id = $1" + _REVERSAL_WHERE,
    ),
)
PERIOD_ENTITY_BY_FIELD: Final = MappingProxyType({entity.field: entity for entity in PERIOD_ENTITIES})
PERIOD_ENTITY_BY_TYPE: Final = MappingProxyType({entity.entity_type: entity for entity in PERIOD_ENTITIES})
PERIOD_ENTITY_BY_TABLE: Final = MappingProxyType({entity.table: entity for entity in PERIOD_ENTITIES})
PERIOD_END_VALUE: Final = "budget_period_end"
CHARGES_FIELD: Final = "budget_period_charges"

_CHARGES: Final = TypeAdapter(tuple[BudgetPeriodCharge, ...])
_TIMESTAMP: Final = TypeAdapter(datetime)
_RELATIVE_TOLERANCE: Final = 1e-9


def ledger_period_key(ledger_entity: str) -> str:
    return f"{ledger_entity}_budget_period_end"


def _parsed(value: object) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        return None
    try:
        return _TIMESTAMP.validate_python(value)
    except ValidationError:
        return None


def _utc_naive(value: object) -> datetime | None:
    parsed: Final = _parsed(value)
    if parsed is None or parsed.tzinfo is None:
        return parsed
    try:
        return parsed.astimezone(timezone.utc).replace(tzinfo=None)
    except OverflowError:
        return None


def canonical_period_end(value: object) -> str | None:
    """The naive-UTC microsecond form the reset SQL binds, or None for anything that is not a timestamp."""
    parsed: Final = _utc_naive(value)
    return None if parsed is None else parsed.isoformat(timespec="microseconds")


def recorded_period_ends(boundaries: Mapping[str, object], recorded_at: datetime) -> Mapping[str, str]:
    """Each entity's period end, keyed by ledger entity, kept only when `recorded_at` is strictly before it."""
    recorded: Final = _utc_naive(recorded_at)
    if recorded is None:
        return MappingProxyType({})
    ends: Final = tuple(
        (entity.ledger_entity, _utc_naive(boundaries.get(entity.auth_boundary_key))) for entity in PERIOD_ENTITIES
    )
    return MappingProxyType(
        {
            ledger_entity: end.isoformat(timespec="microseconds")
            for ledger_entity, end in ends
            if end is not None and recorded < end
        }
    )


def _valid(charge: BudgetPeriodCharge) -> bool:
    return (
        bool(charge["entity_id"])
        and isfinite(charge["spend"])
        and charge["spend"] > 0
        and canonical_period_end(charge["budget_period_end"]) == charge["budget_period_end"]
    )


def charges_in(transactions: Mapping[str, object]) -> tuple[BudgetPeriodCharge, ...]:
    """Charges a buffered payload carries. A missing or malformed list yields none, so its totals charge as before."""
    raw: Final = transactions.get(CHARGES_FIELD)
    if raw is None:
        return ()
    try:
        parsed: Final = _CHARGES.validate_python(raw)
    except ValidationError:
        return ()
    return tuple(charge for charge in parsed if _valid(charge))


def _identity(charge: BudgetPeriodCharge) -> tuple[str, str, str]:
    return charge["field"], charge["entity_id"], charge["budget_period_end"]


def summed_charges(charges: Iterable[BudgetPeriodCharge]) -> tuple[BudgetPeriodCharge, ...]:
    return tuple(
        BudgetPeriodCharge(
            field=field, entity_id=entity_id, budget_period_end=period_end, spend=fsum(c["spend"] for c in group)
        )
        for (field, entity_id, period_end), group in groupby(sorted(charges, key=_identity), key=_identity)
    )


def with_charges(
    transactions: DBSpendUpdateTransactions, charges: Sequence[BudgetPeriodCharge]
) -> DBSpendUpdateTransactions:
    if not charges:
        return transactions
    return {**transactions, "budget_period_charges": tuple(charges)}


def _entity_identity(charge: BudgetPeriodCharge) -> tuple[str, str]:
    return charge["field"], charge["entity_id"]


def charges_by_entity(
    charges: Iterable[BudgetPeriodCharge],
) -> Mapping[tuple[str, str], tuple[BudgetPeriodCharge, ...]]:
    return MappingProxyType(
        {identity: tuple(group) for identity, group in groupby(sorted(charges, key=_identity), key=_entity_identity)}
    )


def _within(total: float, part: float) -> bool:
    return part <= total + _RELATIVE_TOLERANCE * max(1.0, abs(total))


def _kept_charges(named: tuple[BudgetPeriodCharge, ...], total: float) -> tuple[BudgetPeriodCharge, ...]:
    return named if _within(total, fsum(charge["spend"] for charge in named)) else ()


def consistent_charges(
    charges: Sequence[BudgetPeriodCharge], field: BudgetPeriodField, totals: Mapping[str, float]
) -> tuple[BudgetPeriodCharge, ...]:
    """An entity's charges, dropped together when they exceed the total they are part of."""
    by_entity: Final = charges_by_entity(charges)
    return tuple(
        chain.from_iterable(
            _kept_charges(by_entity.get((field, entity_id), ()), total) for entity_id, total in sorted(totals.items())
        )
    )


def requeue_parts(named: tuple[BudgetPeriodCharge, ...], total: float) -> tuple[tuple[float, str | None], ...]:
    """Splits one entity's buffered total back into per-period amounts plus whatever named no period."""
    named_spend: Final = fsum(charge["spend"] for charge in named)
    if not named or not _within(total, named_spend):
        return ((total, None),)
    remainder: Final = total - named_spend
    rest: Final = () if abs(remainder) <= _RELATIVE_TOLERANCE * max(1.0, abs(total)) else ((remainder, None),)
    return (*((charge["spend"], charge["budget_period_end"]) for charge in named), *rest)


def spend_update_item(
    entity_type: Litellm_EntityType, entity_id: str, cost: float | None, period_end: str | None
) -> SpendUpdateQueueItem:
    if period_end is None:
        return SpendUpdateQueueItem(entity_type=entity_type, entity_id=entity_id, response_cost=cost)
    return SpendUpdateQueueItem(
        entity_type=entity_type, entity_id=entity_id, response_cost=cost, budget_period_end=period_end
    )


class ReversalBatch(Protocol):
    def execute_raw(self, query: LiteralString, *args: object) -> None: ...


def queue_period_reversals(
    batcher: ReversalBatch,
    field: BudgetPeriodField,
    totals: Mapping[str, float],
    charges: Sequence[BudgetPeriodCharge],
    *,
    rollover_enabled: bool,
    now: datetime,
) -> None:
    """Runs after the batch's increments, so each reversal only takes back spend this batch just added."""
    current: Final = canonical_period_end(now)
    if rollover_enabled or current is None or not charges:
        return
    sql: Final = PERIOD_ENTITY_BY_FIELD[field].reversal_sql
    for charge in consistent_charges(charges, field, totals):
        if charge["budget_period_end"] < current:
            batcher.execute_raw(sql, charge["entity_id"], repr(charge["spend"]), charge["budget_period_end"])
