# wandb_log.py
"""Optional Weights & Biases logging of an evaluation (off by default: --wandb-mode online|offline switches it on)."""

from collections.abc import Iterable


def log_eval(
    name: str,
    job_type: str,
    config: dict,
    headline: dict,
    table: list[dict] | None = None,
    tags: Iterable[str] = (),
    mode: str = "disabled",
    files: Iterable[str] = (),
    notes: str | None = None,
    project: str = "mofsolver",
) -> str | None:
    """The URL of the run, None when disabled. table: one dict per structure, logged as 'per_structure'."""
    if mode == "disabled":
        return None
    import wandb  # optional dependency

    run = wandb.init(
        project=project, name=name, job_type=job_type, config=config, tags=list(tags), mode=mode, notes=notes
    )
    run.summary.update(headline)
    if table:
        columns = list(table[0])
        run.log({"per_structure": wandb.Table(columns=columns, data=[[row.get(c) for c in columns] for row in table])})
    for path in files:
        wandb.save(str(path), policy="now")
    url = run.url
    run.finish()
    return url
