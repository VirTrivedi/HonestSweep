import honestsweep as hs


def mk(tmp_path, data, fn, name="t"):
    """A Study rooted at ``tmp_path/name`` with ``fn`` registered as its strategy."""
    s = hs.Study(name, data=data, root=tmp_path / name)
    s.strategy(fn)
    return s


def run(s, grid, **kw):
    """``s.run`` serially and without a progress bar unless the caller says otherwise."""
    kw.setdefault("n_jobs", 1)
    kw.setdefault("progress", False)
    return s.run(grid, **kw)


def run_opt(study, space, *, sampler, n_trials=None, **kw):
    """Adaptive search through the Optuna adapter: ``run(study, sampler, space, n_trials, ...)``."""
    from honestsweep.adapters.optuna import run as run_adapter
    return run_adapter(study, sampler, space, n_trials, **kw)
