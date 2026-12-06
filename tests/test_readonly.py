import pytest

from karolin.sources import readonly_http as h


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH"])
def test_cloudflare_client_refuses_writes(method):
    with pytest.raises(h.ReadOnlyViolation):
        h.request("https://api.cloudflare.com/client/v4/accounts/x/r2/buckets", method=method)
