

# ---- a1 diagnostic: dump aiter fused_moe dispatch sources and tuned fmoe rows ----
# Writes files into the engine control dir only; changes no computation.

def _a1_moe_diag():
    import glob as _glob
    import inspect as _inspect
    import io as _io
    import json as _json2
    import os as _os2
    import tarfile as _tar

    root = _os2.environ.get("NEXUS_COMPILER_ENGINE_CONTROL_DIR")
    if not root:
        return
    out = {
        "pid": _os2.getpid(),
        "env": {
            k: v
            for k, v in _os2.environ.items()
            if k.startswith(("AITER", "SGLANG", "HIP", "TRITON", "FLYDSL"))
        },
    }
    try:
        import aiter as _ai
        import aiter.fused_moe as _fm

        out["aiter_file"] = _ai.__file__
        out["fused_moe_file"] = _fm.__file__
        out["fm_sig"] = str(_inspect.signature(_fm.fused_moe))
        base = _os2.path.dirname(_ai.__file__)
        out["fmoe_rows"] = []
        csvs = sorted(
            set(_glob.glob(_os2.path.join(base, "configs", "**", "*moe*.csv"), recursive=True))
        )
        for p in csvs:
            try:
                with open(p) as f:
                    lines = f.read().splitlines()
                hits = [l for l in lines[1:] if ",5120,1152," in l]
                out["fmoe_rows"].append(
                    {"path": p, "header": lines[0] if lines else "", "hits": hits[:400]}
                )
            except Exception as e:  # noqa
                out["fmoe_rows"].append({"path": p, "err": repr(e)})
        buf = _io.BytesIO()
        seen = set()
        with _tar.open(fileobj=buf, mode="w:gz") as t:
            pats = [
                "fused_moe*.py",
                "ops/flydsl/**/*.py",
                "ops/moe*.py",
                "ops/triton/moe/**/*.py",
                "ops/triton/_triton_kernels/moe/**/*.py",
                "jit/core.py",
            ]
            for pat in pats:
                for p in _glob.glob(_os2.path.join(base, pat), recursive=True):
                    if p in seen or _os2.path.getsize(p) > 3_000_000:
                        continue
                    seen.add(p)
                    t.add(p, arcname=_os2.path.relpath(p, base))
            for p in csvs:
                if p not in seen and _os2.path.getsize(p) < 5_000_000:
                    seen.add(p)
                    t.add(p, arcname=_os2.path.relpath(p, base))
        with open(_os2.path.join(root, f"a1_aiter_src_{_os2.getpid()}.tar.gz"), "wb") as f:
            f.write(buf.getvalue())
        out["packed"] = len(seen)
        # names of kernel-producing modules under aiter (to find mfma_moe1 / gemm2_a4w4)
        names = []
        for p in _glob.glob(_os2.path.join(base, "**", "*.py"), recursive=True):
            try:
                with open(p, errors="ignore") as f:
                    s = f.read()
                if "mfma_moe1" in s or "a4w4_port" in s or "v2out" in s or "fp8q_sort" in s:
                    names.append(p)
            except Exception:
                pass
        out["kernel_src_hits"] = names
        buf2 = _io.BytesIO()
        with _tar.open(fileobj=buf2, mode="w:gz") as t:
            for p in names:
                if p not in seen and _os2.path.getsize(p) < 3_000_000:
                    t.add(p, arcname=_os2.path.relpath(p, base))
        with open(_os2.path.join(root, f"a1_aiter_hits_{_os2.getpid()}.tar.gz"), "wb") as f:
            f.write(buf2.getvalue())
    except Exception as e:  # noqa
        out["err"] = repr(e)
    with open(_os2.path.join(root, f"a1_moe_diag_{_os2.getpid()}.json"), "w") as f:
        _json2.dump(out, f, default=str)


try:
    _a1_moe_diag()
except Exception:
    pass
