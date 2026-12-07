"""Build the vendored FreeGSnke STEP machine pickles from OpenSTEP IDSs.

Downloads checksum-pinned EB-CC ``pf_active`` (14 coils wired as 7 up/down
series pairs) and ``wall`` IDSs into ``outputs/openstep/`` and writes
``tools/equilibria/machines/STEP/STEP_{active_coils,limiter}.pickle``.
"""

from __future__ import annotations

import hashlib
import math
import pickle
import urllib.request
from pathlib import Path

import h5py
import numpy as np

_CACHE = Path(__file__).resolve().parents[2] / "outputs" / "openstep"
_OUT = Path(__file__).resolve().parent / "machines" / "STEP"
_RAW = "https://raw.githubusercontent.com/ukaea/OpenSTEP"
_FREE_BOUNDARY = (
    "60b0ec2f6a036b9dc6a79dd52e9a20dec24c9930",
    "eb-cc/freeboundary/STEP_SPP_001_EBCC_freeboundary.nc",
    "b2391ae94b6a9c696d8bbb27b91999f6c93c8664afc06471cb889024146751a4",
)
_WALL = (
    "a00624360a7c3c8020208415e822d932119071bc",
    "wall/STEP_SPP_001_wall.nc",
    "2ee7736a829d727dd5c08d1f450b1121dc0297a2162744eb1074a9949c5af460",
)


def _fetch(commit: str, path: str, sha256: str) -> Path:
    local = _CACHE / Path(path).name
    if not local.is_file():
        local.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{_RAW}/{commit}/{path}", local)
    digest = hashlib.sha256(local.read_bytes()).hexdigest()
    if digest != sha256:
        raise ValueError(f"{local}: sha256 {digest} does not match pinned {sha256}")
    return local


def active_coils(path: Path) -> dict[str, dict[str, dict]]:
    """One FreeGSnke circuit per released up/down coil pair."""
    with h5py.File(path) as f:
        pf = f["pf_active/0"]
        names = [name.decode() for name in pf["coil.name"][()]]
        counts = pf["coil.element:shape"][()][:, 0]
        g = "coil.element.geometry.rectangle."
        r, z, w, h = (pf[g + k][()] for k in ("r", "z", "width", "height"))
        turns = pf["coil.element.turns_with_sign"][()]
        resistance = pf["coil.resistance"][()]

    coils: dict[str, dict[str, dict]] = {}
    for i, name in enumerate(names):
        n = counts[i]
        fraction = turns[i, :n]
        if not np.allclose(fraction, fraction[0]):
            raise ValueError(f"{name}: non-uniform element turns are unsupported")
        d_r, d_z = float(w[i, :n].mean()), float(h[i, :n].mean())
        circuit, half = (
            (name.removesuffix("_r"), "L") if name.endswith("_r") else (name, "U")
        )
        coils.setdefault(circuit.removesuffix("_coil"), {})[half] = {
            "R": r[i, :n].copy(),
            "Z": z[i, :n].copy(),
            "dR": d_r,
            "dZ": d_z,
            "multiplier": float(abs(fraction[0])),
            "polarity": float(np.sign(fraction[0])),
            "resistivity": float(
                resistance[i] * d_r * d_z / (2.0 * math.pi * r[i, :n].sum())
            ),
        }
    return coils


def limiter(path: Path) -> list[dict[str, float]]:
    """First-wall contour as FreeGSnke limiter points."""
    with h5py.File(path) as f:
        outline = "wall/0/description_2d.limiter.unit.outline."
        r = f[outline + "r"][()].ravel()
        z = f[outline + "z"][()].ravel()
    return [{"R": float(ri), "Z": float(zi)} for ri, zi in zip(r, z, strict=True)]


def ids_profiles(equilibrium: h5py.Group, min_psi_n: float = 0.0) -> dict:
    """Ip and p'/FF' of one IMAS equilibrium IDS on normalized poloidal flux."""

    def scalar(key: str) -> float:
        return float(np.ravel(equilibrium[key][()])[0])

    psi = equilibrium["time_slice.profiles_1d.psi"][0]
    axis = scalar("time_slice.global_quantities.psi_axis")
    span = scalar("time_slice.global_quantities.psi_boundary") - axis
    psi_n = (psi - axis) / span
    keep = psi_n >= min_psi_n
    return {
        "Ip": scalar("time_slice.global_quantities.ip"),
        "psi_n": psi_n[keep],
        "pprime": equilibrium["time_slice.profiles_1d.dpressure_dpsi"][0][keep] * span,
        "ffprime": equilibrium["time_slice.profiles_1d.f_df_dpsi"][0][keep] * span,
    }


def free_boundary_seed() -> dict:
    """Released EB-CC Fiesta circuit currents [A] with its Ip and p'/FF'."""
    with h5py.File(_fetch(*_FREE_BOUNDARY)) as f:
        pf = f["pf_active/0"]
        names = [name.decode() for name in pf["circuit.name"][()]]
        currents = pf["circuit.current.data"][:, 0]
        seed = ids_profiles(f["equilibrium/0"])
    return {**seed, "currents": dict(zip(names, currents.tolist(), strict=True))}


def main() -> None:
    _OUT.mkdir(parents=True, exist_ok=True)
    outputs = {
        "STEP_active_coils.pickle": active_coils(_fetch(*_FREE_BOUNDARY)),
        "STEP_limiter.pickle": limiter(_fetch(*_WALL)),
    }
    for name, data in outputs.items():
        with (_OUT / name).open("wb") as stream:
            pickle.dump(data, stream, protocol=4)
        print(f"wrote {_OUT / name}")


if __name__ == "__main__":
    main()
