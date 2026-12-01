This directory exists only as a marker.

`MOSAIC_final_analysis_executed.ipynb` locates its data root by walking up from
the working directory until it finds a folder containing `src/`:

    ROOT = Path.cwd()
    if not (ROOT / "src").exists():
        ROOT = next((p for p in Path.cwd().parents if (p / "src").exists()), Path.cwd())

So `notebook_inputs/` is a valid root for the notebook. The project's real
source lives in `../code/src/`; nothing here is executable.
