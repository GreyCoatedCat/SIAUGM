"""Pembatas pemakaian publik."""

from app import RateLimiter


def test_per_ip_and_global_limits():
    rl = RateLimiter(per_minute=2, per_day=3, global_per_minute=4)
    assert rl.check("a") is None and rl.check("a") is None
    assert "Terlalu banyak" in rl.check("a")
    assert rl.check("b") is None and rl.check("b") is None
    assert "ramai" in rl.check("c")  # batas global 4/menit tercapai


def test_daily_limit():
    rl = RateLimiter(per_minute=0, per_day=2, global_per_minute=0)
    assert rl.check("x") is None and rl.check("x") is None
    assert "harian" in rl.check("x")
