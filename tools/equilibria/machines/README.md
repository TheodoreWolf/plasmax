# Vendored FreeGSnke machine descriptions

Tokamak machine descriptions (active PF coils, passive structures, and the shared
limiter/wall contour) consumed by `tools/equilibria/generate_equilibrium.py` via
`freegsnke.build_machine.tokamak`.

## Provenance

ITER and SPARC files are copied verbatim from the
[FreeGSnke](https://github.com/FusionComputingLab/freegsnke) repository,
`machine_configs/`, at commit `fa51e33c77d5d7f9dad64dacf3dbb2df9dbc9425`.

| Dir | Source | Files | Retained limiter SHA-256 |
|---|---|---|---|
| `ITER/` | FreeGSnke (from FUSE.jl) | `ITER_{active_coils,passive_coils,limiter}.pickle` | `8c182b5cfd19142ba5e573960b52172cf8d67a870332a82bd5d0ee67439a3d64` |
| `SPARC/` | FreeGSnke (from SPARCPublic) | `SPARC_{active_coils,passive_coils,limiter}.pickle` | `2d345bc8b67dbf77b4e0715461ccf1c185d9fd8319d931836d9f57faa1d9126c` |
| `STEP/` | OpenSTEP (via `openstep_machine.py`) | `STEP_{active_coils,limiter}.pickle` | `508af9df30d8442b12ce2050644ebce08aa98635b07a72f4ea882e649f75d58b` |

In the upstream ITER and SPARC descriptions, each machine's `wall` and `limiter`
pickle was byte-for-byte identical. plasmax retains only the limiter copy and
passes that same path to both FreeGSnke arguments.

`STEP/` is converted by `tools/equilibria/openstep_machine.py` from
checksum-pinned [OpenSTEP](https://github.com/ukaea/OpenSTEP) SPP-001 IDSs
(CC-BY-4.0, DOI `10.14468/07jt-s540`): the 14 EB-CC PF coils wired as 7
up/down series pairs (commit `60b0ec2f6a036b9dc6a79dd52e9a20dec24c9930`) and
the first-wall contour used as limiter/wall (commit
`a00624360a7c3c8020208415e822d932119071bc`); no passive structures are released.

These are Python pickles loaded by FreeGSnke at equilibrium-generation time only;
they are not imported during RL training.
