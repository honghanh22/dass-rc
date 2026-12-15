"""Dùng lại rc_selections/<tên>.json khi đầu vào không đổi: dấu vân tay phải đổi khi bất kỳ đầu vào nào đổi."""

import os
from types import SimpleNamespace

from dass.pipeline.stages.rc import selection_fingerprint
from dass.selection.rc import RCParams


def _fp(tmp_path, **kw):
    args = dict(params=RCParams(eta=0.5, mu_percentile=25, sigma=1, alpha=0.5, delta=0.0, lam=1.0),
                methods=("A0", "A6"), k={"a": 3, "b": 5}, seed=1, confirmed={"a": []}, rename=None)
    args.update(kw)
    return selection_fingerprint(SimpleNamespace(rc_cache_npz=tmp_path / "c.npz"), **args)


def test_fingerprint_stable_and_sensitive(tmp_path):
    cache = tmp_path / "c.npz"
    cache.write_bytes(b"x")
    base = _fp(tmp_path)
    assert base == _fp(tmp_path)
    assert base != _fp(tmp_path, seed=2)
    assert base != _fp(tmp_path, k={"a": 3, "b": 6})
    assert base != _fp(tmp_path, methods=("A0",))
    assert base != _fp(tmp_path, confirmed={"a": ["x.png"]})
    assert base != _fp(tmp_path, params=RCParams(eta=0.4, mu_percentile=25, sigma=1, alpha=0.5, delta=0.0, lam=1.0))
    st = cache.stat()
    os.utime(cache, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))   # cache tính lại -> không dùng lại
    assert base != _fp(tmp_path)
