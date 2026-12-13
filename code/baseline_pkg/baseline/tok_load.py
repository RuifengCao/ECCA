"""tok_load.py — tokenizer resolution ladder for the ``n_subwords`` feature.

Observed failure mode: capture runs pull model weights via **ModelScope**
(the pipeline default), so the HF cache never holds the tokenizer files;
when the box's route to huggingface.co is flaky, the plain online fetch
dies in an SSL handshake timeout — after both gates already passed. A
missing lexical feature must never kill such a run.

Ladder (first success wins; every failure is recorded and logged):

1. ``--tokenizer-path`` — an explicit local directory, ultimate override;
2. **HF cache, offline** (``local_files_only=True``) — instant, no network;
3. **ModelScope snapshot** — ``presets.MODELS[model_key].ms_id`` (falling
   back to ``hf_id`` per the preset contract) through
   ``modelscope.snapshot_download(cache_dir=...)``: offline-fast when the
   capture runs already cached it, and reachable from boxes where HF is not;
4. plain online HF — last resort.

If everything fails the caller drops ``n_subwords`` (recorded in
``params.no_subwords`` / ``params.tokenizer_source``) and the run continues.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple


def _default_loaders(model_key: str, hf_id: Optional[str],
                     cache_dir: Optional[str], explicit_path: Optional[str]
                     ) -> List[Tuple[str, Callable]]:
    out: List[Tuple[str, Callable]] = []

    if explicit_path:
        def _explicit():
            from transformers import AutoTokenizer
            return AutoTokenizer.from_pretrained(explicit_path,
                                                 trust_remote_code=True)
        out.append(("--tokenizer-path", _explicit))

    if hf_id:
        def _hf_offline():
            from transformers import AutoTokenizer
            return AutoTokenizer.from_pretrained(
                hf_id, cache_dir=cache_dir, local_files_only=True,
                trust_remote_code=True)
        out.append(("HF cache (offline)", _hf_offline))

    def _modelscope():
        import presets                      # pipeline module (on sys.path)
        spec = presets.MODELS[model_key]
        ms = getattr(spec, "ms_id", "") or getattr(spec, "hf_id", None)
        if not ms:
            raise RuntimeError("no ModelScope/HF id in the preset")
        from modelscope import snapshot_download
        path = (snapshot_download(ms, cache_dir=cache_dir)
                if cache_dir else snapshot_download(ms))
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    out.append(("ModelScope snapshot", _modelscope))

    if hf_id:
        def _hf_online():
            from transformers import AutoTokenizer
            return AutoTokenizer.from_pretrained(
                hf_id, cache_dir=cache_dir, trust_remote_code=True)
        out.append(("HF online", _hf_online))

    return out


def load_tokenizer(model_key: str, hf_id: Optional[str],
                   cache_dir: Optional[str] = None,
                   explicit_path: Optional[str] = None,
                   logger=None, loaders=None):
    """Try the ladder; return ``(tokenizer_or_None, source_or_None, reasons)``.

    ``loaders`` (a list of ``(name, zero-arg callable)``) is injectable for
    tests; the default ladder is built lazily so nothing heavyweight is
    imported unless a rung actually runs.
    """
    attempts = loaders if loaders is not None else _default_loaders(
        model_key, hf_id, cache_dir, explicit_path)
    reasons: List[str] = []
    for name, fn in attempts:
        try:
            tok = fn()
        except Exception as e:
            reasons.append(f"{name}: {type(e).__name__}: {e}")
            if logger:
                logger.info(f"[baseline] tokenizer via {name} failed "
                            f"({type(e).__name__}) — trying the next rung")
            continue
        if tok is None:
            reasons.append(f"{name}: returned None")
            continue
        if logger:
            logger.info(f"[baseline] tokenizer resolved via {name}")
        return tok, name, reasons
    return None, None, reasons
