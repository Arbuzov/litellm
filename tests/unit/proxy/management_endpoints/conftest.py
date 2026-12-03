from collections.abc import Awaitable, Callable, Iterator, Mapping

import pytest

from litellm.repositories import budget_limits_repository


async def _write_on_mocked_db(
    prisma_client: object,
    table: str,
    row_id: str,
    data: Mapping[str, object],
    write: Callable[[object, Mapping[str, object]], Awaitable[object]],
) -> object:
    return await write(getattr(prisma_client, "db"), data)


@pytest.fixture(autouse=True)
def _writes_metadata_on_the_mocked_db(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The endpoint tests here mock Prisma without transactions, so a metadata write that keeps the budget reset
    record runs straight on the mocked tables. tests/unit/repositories/test_budget_limits_repository.py and the
    PostgreSQL integration tests cover the locked merge itself."""
    monkeypatch.setattr(budget_limits_repository, "write_preserving_reset_record", _write_on_mocked_db)
    yield
