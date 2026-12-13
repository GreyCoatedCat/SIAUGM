"""Pengamanan untuk deploy publik: IP pengunjung tidak bisa dipalsukan, header keamanan, tanpa dokumentasi API."""

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

import app as app_mod


def _req(xff: str | None, peer: str = "10.0.0.5") -> Request:
    headers = [(b"x-forwarded-for", xff.encode())] if xff is not None else []
    return Request({"type": "http", "method": "GET", "path": "/", "headers": headers, "client": (peer, 1234)})


@pytest.mark.parametrize("hops,xff,expected", [
    (1, "203.0.113.9", "203.0.113.9"),                    # Caddy: hanya IP asli
    (1, "1.2.3.4, 203.0.113.9", "203.0.113.9"),           # entri kiri dikirim klien sendiri: diabaikan
    (2, "1.2.3.4, 203.0.113.9, 10.1.1.1", "203.0.113.9"),  # dua lapis proxy
    (2, "203.0.113.9", "203.0.113.9"),
    (1, None, "10.0.0.5"),                                # tanpa header: alamat koneksi
    (0, "1.2.3.4", "10.0.0.5"),                           # tanpa proxy: header tidak dipercaya sama sekali
])
def test_client_ip_ignores_spoofed_forwarded_for(monkeypatch, hops, xff, expected):
    monkeypatch.setattr(app_mod, "TRUSTED_PROXY_HOPS", hops)
    assert app_mod.client_ip(_req(xff)) == expected


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(app_mod, "ADMIN_TOKEN", "uji-token-admin-0123456789")
    monkeypatch.setattr(app_mod, "_admin_fail", {})
    return TestClient(app_mod.app)  # tanpa lifespan


def test_admin_lockout_cannot_be_bypassed_with_forged_ip(client):
    codes = [client.get("/api/admin/status", headers={"Authorization": "Bearer salah-salah-salah-salah",
                                                       "X-Forwarded-For": f"198.51.100.{i}, 203.0.113.9"}).status_code
             for i in range(11)]
    assert codes[:10] == [401] * 10 and codes[10] == 429


def test_security_headers(client):
    page = client.get("/")
    csp = page.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "frame-ancestors 'none'" in csp and "unsafe-eval" not in csp
    assert page.headers["x-frame-options"] == "DENY" and page.headers["x-content-type-options"] == "nosniff"
    assert "strict-transport-security" not in page.headers          # http / localhost: tanpa HSTS
    api = client.get("/api/health")
    assert api.headers["x-content-type-options"] == "nosniff" and "content-security-policy" not in api.headers
    https = TestClient(app_mod.app, base_url="https://siaugm.example.com").get("/api/health")
    assert https.headers["strict-transport-security"].startswith("max-age=")
    assert "strict-transport-security" not in TestClient(app_mod.app, base_url="https://localhost").get("/").headers


def test_no_api_docs(client):
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404
