# Equilibrium generation venv (FreeGSnke)

`tools/equilibria/generate_equilibrium.py` produces the per-scenario EQDSK
geometry files in `src/plasmax/configs/data/` using
[FreeGSnke](https://github.com/FusionComputingLab/freegsnke), a free-boundary
Grad–Shafranov solver.

**Why a separate venv?** FreeGSnke pins `numpy<2` while TORAX requires `numpy>2`
— they cannot coexist. Installing FreeGSnke into the main project venv breaks
TORAX (and makes the project unresolvable). So FreeGSnke lives here, isolated.
The generated `.eqdsk` files are committed, so training never needs this venv.

## Create the venv

```bash
uv venv tools/equilibria/.venv --python 3.12
VIRTUAL_ENV=tools/equilibria/.venv uv pip install "freegsnke==3.1.1" tyro
```

(FreeGSnke 3.1.1 installs the `freegs4e` GS backend and its `freegs4e.geqdsk`
EQDSK writer; STEP equilibria were generated with this version.)

## Generate equilibria

```bash
# all scenarios -> src/plasmax/configs/data/{iter_*,sparc_*,step_spp_001_ec_hd}_ip*.eqdsk
tools/equilibria/.venv/bin/python tools/equilibria/generate_equilibrium.py

# a single scenario
tools/equilibria/.venv/bin/python tools/equilibria/generate_equilibrium.py --scenario step_spp_001_ec_hd
```

## Validate (in the main venv)

```bash
uv run pytest local_tests/geometry_eqdsk_test.py -v
```

This gitignored local test reads each EQDSK back through TORAX and checks
physical R0/a/B0/Ip/q — it needs only TORAX, not FreeGSnke.

## Notes

- Machine descriptions (PF coils, passive structures, and limiter/wall) are
  vendored under `tools/equilibria/machines/{ITER,SPARC,STEP}` — see that
  directory's README. `openstep_machine.py` rebuilds the STEP pickles from
  OpenSTEP; the generator reuses each machine's limiter contour as both
  limiter and wall.
- `.venv/` here is git-ignored; recreate it with the commands above.
