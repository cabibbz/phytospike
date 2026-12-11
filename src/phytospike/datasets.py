"""Sample recordings and access to the public plant electrophysiology library."""

from __future__ import annotations

import json
import os
import urllib.request
import zipfile
from importlib import resources
from pathlib import Path

import numpy as np

from .recording import Marker, Recording

__all__ = ["SAMPLES", "load_sample", "fetch_plant_library", "LIBRARY_CITATION"]

SAMPLES = ("mimosa_tap", "drosera_fire", "dionaea_touch")

LIBRARY_CITATION = (
    "Madariaga D, Arro D, Irarrazaval C, Soto A, Guerra F, Romero A, Ovalle F, Fedrigolli E, "
    "DesRosiers T, Serbe-Kamp E, Marzullo T (2024). A library of electrophysiological "
    "responses in plants: a model of transversal education and open science. Plant Signaling "
    "& Behavior 19(1):2310977. doi:10.1080/15592324.2024.2310977 (CC BY 4.0)"
)

_LIBRARY_URL = (
    "https://zenodo.org/api/records/20577639/files/"
    "TAMC_PLANTAS_DERIVED_DATASET_ZENODO_v1_PIPELINE_READY_LIGHT.zip/content"
)


def load_sample(name: str = "mimosa_tap") -> Recording:
    """Load a bundled real recording (100 Hz). See ``SAMPLES`` for the names.

    The recordings come from the library of Madariaga et al. (2024), CC BY 4.0; cite
    ``LIBRARY_CITATION`` if you use them. Amplitudes are uncalibrated ADC counts.
    """
    if name not in SAMPLES:
        raise KeyError(f"unknown sample {name!r}; have {SAMPLES}")
    with resources.files("phytospike.data").joinpath(f"{name}.npz").open("rb") as fh:
        with np.load(fh, allow_pickle=False) as npz:
            data = npz["data"].astype(float)
            meta = json.loads(str(npz["meta"]))
    markers = [Marker(str(lab), float(t)) for lab, t in meta.pop("markers")]
    spacing = meta.get("electrode_spacing_mm_from_filename")
    positions = [0.0, float(spacing)] if spacing and data.shape[0] == 2 else None
    return Recording(
        data=data, fs=float(meta.pop("fs")), units="counts", markers=markers,
        positions_mm=positions, meta=meta,
    )


def fetch_plant_library(dest: str | os.PathLike, overwrite: bool = False) -> Path:
    """Download the full library (361 recordings, 22 genera, about 80 MB) into ``dest``.

    Only ``.wav`` recordings and their ``-events.txt`` marker files are extracted. Returns
    the folder that holds one sub-folder per genus. Read the files with
    :func:`phytospike.read_byb`. Cite ``LIBRARY_CITATION``.
    """
    dest = Path(dest).resolve()
    out = dest / "data" / "raw_plants"
    if out.exists() and any(out.iterdir()) and not overwrite:
        return out
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "plant_library.zip"
    request = urllib.request.Request(_LIBRARY_URL, headers={"User-Agent": "phytospike"})
    with urllib.request.urlopen(request, timeout=120) as resp, open(archive, "wb") as fh:  # noqa: S310
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith((".wav", "-events.txt")):
                continue
            target = (dest / info.filename).resolve()
            if dest not in target.parents:  # refuse paths that escape the destination
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                dst.write(src.read())
    archive.unlink()
    return out
