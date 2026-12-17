"""Finite separate workflow allowances; no acquisition or execution on import."""


def budgets():
    base = dict(read_bytes=512*1024**2, write_bytes=4*1024**3, retained_bytes=512*1024**2,
                files=200000, downloads=192, solver_nodes=5000000, candidates=12288,
                cases=8192, tokenizer_positions=16000000, model_calls=4000000,
                source_positions=10000000000, answer_positions=4000000,
                canvas_positions=4000000, asset_read_bytes=2*1024**4,
                bootstrap_draws=32000000)
    result = {}
    for kind in ("acquire", "prepare", "plan", "evaluate"):
        cap = dict(base)
        if kind != "evaluate":
            cap.update(model_calls=1, source_positions=1, answer_positions=1,
                       canvas_positions=1, asset_read_bytes=1, bootstrap_draws=1,
                       write_bytes=128*1024**2, retained_bytes=128*1024**2)
        attempts = 4 if kind == "evaluate" else 2
        result[kind] = dict(attempts=attempts, per_attempt=cap,
                            aggregate={k: v*attempts for k, v in cap.items()},
                            wall_seconds=None if kind == "evaluate" else 600,
                            stall_seconds=14400)
    return result
