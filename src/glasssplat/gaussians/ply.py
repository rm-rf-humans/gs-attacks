from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from glasssplat.gaussians.model import GaussianModel


def read_ply_vertices(path: str | Path) -> dict[str, np.ndarray]:
    types = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1",
             "uint8": "u1", "int": "<i4", "int32": "<i4"}
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path}: not a PLY file")
        props, n, fmt = [], 0, None
        while (line := f.readline().strip()) != b"end_header":
            parts = line.decode().split()
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element" and parts[1] == "vertex":
                n = int(parts[2])
            elif parts[0] == "property":
                props.append((parts[2], types[parts[1]]))
        if fmt != "binary_little_endian":
            raise ValueError(f"{path}: unsupported PLY format {fmt}")
        data = np.frombuffer(f.read(n * np.dtype(props).itemsize), dtype=np.dtype(props), count=n)
    return {name: data[name] for name, _ in props}


def load_graphdeco_ply(path: str | Path, device="cpu") -> GaussianModel:
    v = read_ply_vertices(path)
    n_rest = len([k for k in v if k.startswith("f_rest_")])
    K = n_rest // 3 + 1
    sh_degree = int(round(K ** 0.5)) - 1
    col = lambda prefix, m: np.stack([v[f"{prefix}{i}"] for i in range(m)], 1).astype(np.float32)
    f_rest = col("f_rest_", n_rest).reshape(-1, 3, K - 1).transpose(0, 2, 1)
    params = {
        "means": torch.from_numpy(np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)),
        "scales": torch.from_numpy(col("scale_", 3)),
        "quats": torch.from_numpy(col("rot_", 4)),
        "opacities": torch.from_numpy(v["opacity"].astype(np.float32)),
        "sh0": torch.from_numpy(col("f_dc_", 3)[:, None, :]),
        "shN": torch.from_numpy(np.ascontiguousarray(f_rest)),
    }
    return GaussianModel({k: t.to(device) for k, t in params.items()}, sh_degree)


def save_graphdeco_ply(model: GaussianModel, path: str | Path) -> None:
    p = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.params.items()}
    n, K1 = p["shN"].shape[0], p["shN"].shape[1]
    cols = {"x": p["means"][:, 0], "y": p["means"][:, 1], "z": p["means"][:, 2],
            "nx": np.zeros(n, np.float32), "ny": np.zeros(n, np.float32), "nz": np.zeros(n, np.float32)}
    cols.update({f"f_dc_{i}": p["sh0"][:, 0, i] for i in range(3)})
    rest = p["shN"].transpose(0, 2, 1).reshape(n, 3 * K1)
    cols.update({f"f_rest_{i}": rest[:, i] for i in range(3 * K1)})
    cols["opacity"] = p["opacities"]
    cols.update({f"scale_{i}": p["scales"][:, i] for i in range(3)})
    cols.update({f"rot_{i}": p["quats"][:, i] for i in range(4)})
    arr = np.empty(n, dtype=[(k, "<f4") for k in cols])
    for k, c in cols.items():
        arr[k] = c
    header = "ply\nformat binary_little_endian 1.0\n" + f"element vertex {n}\n" + \
             "".join(f"property float {k}\n" for k in cols) + "end_header\n"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(arr.tobytes())
