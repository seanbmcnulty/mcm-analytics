"""Keep Deribit credentials out of the test process.

The box may have DERIBIT_CLIENT_ID / DERIBIT_CLIENT_SECRET in the
environment; tests must not inherit them (they would change unauthenticated
passthrough behaviour, and a failure trace must never show the secret).
"""
import os

import pytest

_DERIBIT_ENV = ("DERIBIT_CLIENT_ID", "DERIBIT_CLIENT_SECRET", "FRED_API_KEY")


@pytest.fixture(autouse=True)
def _isolate_deribit_credentials():
    saved = {k: os.environ.pop(k) for k in _DERIBIT_ENV if k in os.environ}
    try:
        from lib import deribit
        deribit.reset_auth()
        yield
    finally:
        from lib import deribit
        deribit.reset_auth()
        os.environ.update(saved)
