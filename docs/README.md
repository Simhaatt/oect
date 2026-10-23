# docs

`PROTOCOL_RECORD.md` is the protocol file kept during the work (named `FREEZE.md` there). Newest entries are at the top.
Each entry states the rules for a model revision or a test before the runs that applied them, and later the outcome.
The commits that added each entry are in the history of this repository (for example `4fc4987` for the version-4 rules,
`7ae466f` for the D5 protocol).

The file uses the paths of the original working folder. In this repository they are:

| In PROTOCOL_RECORD.md | Here |
|---|---|
| `run/*.py`, `run/d5/` | `code/`, `code/d5/` |
| `run/out/`, `out/` | `out/` when rerun; the shipped copy is `results/out/` |
| `run/FREEZE.md` | `docs/PROTOCOL_RECORD.md` |
| `run/run_*.sh` | `pipelines/history/` (rewritten for this layout as `pipelines/10_...` to `50_...`) |
| `va_build/`, `/opt/ngsrc/` | `spice/released/`, `spice/va_build/`, `spice/src/` |
| the processed data folder (`oect_kaggle_dataset`, `/kaggle/input/oect-transients-dataset`) | `data/processed/` |
