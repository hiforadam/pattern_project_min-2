\
# -*- coding: utf-8 -*-
"""
fastjson.py — tiny shim that prefers orjson when available, else stdlib json.
Drop-in replacement for "import json" via:  import fastjson as json
"""
from __future__ import annotations

# orjson path
try:
    import orjson as _oj  # type: ignore

    def dumps(obj, ensure_ascii: bool = False, indent: int = 2):
        # orjson ignores indent and ensure_ascii; emulate minimal behavior
        # Keep non-ASCII as UTF-8 by default (ensure_ascii=False semantics)
        # Pretty-print by adding newlines when indent>0
        # We avoid heavy pretty-logic for speed; this is a pragmatic shim.
        bs = _oj.dumps(obj, option=0)
        s = bs.decode("utf-8")
        if indent and isinstance(obj, (dict, list)):
            try:
                # re-parse and pretty print via stdlib to keep it simple—but only when asked
                import json as _sj
                return _sj.dumps(obj, ensure_ascii=ensure_ascii, indent=indent)
            except Exception:
                return s
        return s

    def dump(obj, fp, ensure_ascii: bool = False, indent: int = 2):
        fp.write(dumps(obj, ensure_ascii=ensure_ascii, indent=indent))

    def loads(s: str):
        return _oj.loads(s)

    def load(fp):
        return _oj.loads(fp.read())

except Exception:  # fallback
    import json as _sj

    def dumps(obj, ensure_ascii: bool = False, indent: int = 2):
        return _sj.dumps(obj, ensure_ascii=ensure_ascii, indent=indent)

    def dump(obj, fp, ensure_ascii: bool = False, indent: int = 2):
        return _sj.dump(obj, fp, ensure_ascii=ensure_ascii, indent=indent)

    def loads(s: str):
        return _sj.loads(s)

    def load(fp):
        return _sj.load(fp)
