"""
ply.py - Read and write PLY point files with numpy only.

PIPELINE ROLE
-------------
Every point file in this repo is a PLY: the Go MVS cloud that starts a robot
scene (robot_scan.py), the splat.ply and points.ply that training writes
(export.py), and the plant cloud cut out of a trained splat (cloud_compare.py).
This module is the one place that knows the file layout, so none of those
needs Open3D or plyfile.

THE 3DGS SPLAT LAYOUT
---------------------
A splat.ply is an ordinary PLY with one vertex per Gaussian. The fields that
matter here (same names as the original INRIA code):

    x, y, z               centre
    f_dc_0, f_dc_1, f_dc_2  degree-0 spherical harmonic per colour channel
    opacity               stored as a logit (opacity = sigmoid(value))
    scale_0..2, rot_0..3  log size and rotation quaternion (not used here)
"""

from __future__ import annotations

import numpy as np

# Constant of the degree-0 spherical harmonic basis function: Y_0^0 = 1 / (2*sqrt(pi)).
# A Gaussian's base colour is SH_C0 * f_dc + 0.5. Kept here (not in gaussians.py) so
# the file readers work without PyTorch.
SH_C0 = 0.28209479177387814

_PLY_TYPES = {
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
    "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
    "ushort": "u2", "uint16": "u2", "short": "i2", "int16": "i2",
    "uint": "u4", "uint32": "u4", "int": "i4", "int32": "i4",
}
_TYPE_NAMES = {"f4": "float", "f8": "double", "u1": "uchar", "i4": "int"}


def read_ply(path: str) -> np.ndarray:
    """All vertices of a PLY file as a numpy structured array (one field per property).
    Binary little-endian and ASCII files are supported; other elements (faces) are ignored."""
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"{path}: no end_header, not a PLY file")
            line = line.decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break

        fmt = next(l.split()[1] for l in header if l.startswith("format"))
        count, properties, in_vertex = 0, [], False
        for line in header:
            words = line.split()
            if words[:1] == ["element"]:
                in_vertex = words[1] == "vertex"
                if in_vertex:
                    count = int(words[2])
            elif words[:1] == ["property"] and in_vertex:
                if words[1] == "list":
                    raise ValueError(f"{path}: list properties in the vertex element are not supported")
                properties.append((words[2], _PLY_TYPES[words[1]]))

        if fmt == "ascii":
            dtype = np.dtype(properties)
            return np.loadtxt(f, dtype=dtype, max_rows=count, ndmin=1)
        if fmt != "binary_little_endian":
            raise ValueError(f"{path}: PLY format {fmt} is not supported")
        dtype = np.dtype([(name, "<" + t) for name, t in properties])
        return np.frombuffer(f.read(count * dtype.itemsize), dtype=dtype, count=count)


def write_ply(path: str, fields: list[str], data: np.ndarray, dtypes: list[str] | None = None) -> None:
    """Write an (N, F) array as a binary little-endian PLY with one vertex property per column.
    dtypes are numpy codes per column ("f4" by default, "u1" for colours)."""
    dtypes = dtypes or ["f4"] * len(fields)
    structured = np.empty(data.shape[0], dtype=[(f, "<" + d) for f, d in zip(fields, dtypes)])
    for i, f in enumerate(fields):
        structured[f] = data[:, i]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {data.shape[0]}"]
    header += [f"property {_TYPE_NAMES[d]} {f}" for f, d in zip(fields, dtypes)]
    header += ["end_header"]
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        fh.write(structured.tobytes())


def read_points(path: str, default_rgb: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """xyz (N,3) float64 and rgb (N,3) uint8 of a coloured point cloud. Without colours, every
    point gets the grey default_rgb."""
    v = read_ply(path)
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    if "red" in v.dtype.names:
        rgb = np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.uint8)
    else:
        rgb = np.full((len(v), 3), default_rgb, np.uint8)
    return xyz, rgb


def write_points(path: str, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """Coloured point cloud (float xyz, uchar rgb), readable by CloudCompare, MeshLab and Open3D."""
    data = np.concatenate([xyz, rgb], axis=1)
    write_ply(path, ["x", "y", "z", "red", "green", "blue"], data, ["f4"] * 3 + ["u1"] * 3)


def read_splat(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centres (N,3), opacities (N,) in [0,1] and base colours (N,3) in [0,1] of a 3DGS splat.ply."""
    v = read_ply(path)
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    opacity = 1 / (1 + np.exp(-v["opacity"].astype(np.float64)))
    rgb = np.clip(0.5 + SH_C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1), 0, 1)
    return xyz, opacity, rgb
