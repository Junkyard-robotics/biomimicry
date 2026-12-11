"""A minimal, deterministic binary glTF writer and reader: named nodes with one mesh each.

Geometry is stored in the frame of the link it belongs to; ``extras`` on each node carries the
link id and other metadata, and ``asset.extras`` the file's meta block.
"""

from __future__ import annotations

import json
import struct

import numpy as np

from biomimicry.export.mesh import Mesh
from biomimicry.project.io import clean


def quaternions(R: np.ndarray) -> np.ndarray:
    """Unit quaternions (x, y, z, w) of rotation matrices (K, 3, 3), without sign jumps along K."""
    R = np.asarray(R, dtype=float)
    out = np.zeros((len(R), 4))
    for k, m in enumerate(R):
        t = np.trace(m)
        if t > 0:
            s = np.sqrt(t + 1.0) * 2
            v = [
                (m[2, 1] - m[1, 2]) / s,
                (m[0, 2] - m[2, 0]) / s,
                (m[1, 0] - m[0, 1]) / s,
                0.25 * s,
            ]
        else:
            i = int(np.argmax(np.diag(m)))
            j, l = (i + 1) % 3, (i + 2) % 3
            s = np.sqrt(max(1.0 + m[i, i] - m[j, j] - m[l, l], 1e-12)) * 2
            v = [0.0, 0.0, 0.0, (m[l, j] - m[j, l]) / s]
            v[i], v[j], v[l] = 0.25 * s, (m[j, i] + m[i, j]) / s, (m[l, i] + m[i, l]) / s
        out[k] = v
        if k and out[k] @ out[k - 1] < 0:
            out[k] = -out[k]
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


Z_UP_TO_Y_UP = (-0.7071068, 0.0, 0.0, 0.7071068)  # our frame (z up) under a glTF scene (y up)


def write(nodes: list[dict], meta: dict | None = None, animation: dict | None = None) -> bytes:
    """``nodes``: dicts with ``name``, ``mesh`` (:class:`Mesh`), ``color`` (r, g, b[, a]) and ``extras``.

    ``animation`` (optional): ``name``, ``times`` (K,) in seconds and, per node name, ``translation``
    (K, 3) and ``rotation`` (K, 3, 3). The nodes then hang under one root node that turns our z-up
    frame into the y-up frame of glTF, and one animation moves them: a file any glTF viewer plays.
    """
    buffer = bytearray()
    views, accessors, meshes, materials, gl_nodes = [], [], [], [], []

    def add(array: np.ndarray, target: int, kind: str, ctype: int, minmax: bool = False) -> int:
        raw = np.ascontiguousarray(array).tobytes()
        while len(buffer) % 4:
            buffer.append(0)
        views.append(
            {"buffer": 0, "byteOffset": len(buffer), "byteLength": len(raw), "target": target}
        )
        buffer.extend(raw)
        acc = {
            "bufferView": len(views) - 1,
            "componentType": ctype,
            "count": len(array),
            "type": kind,
        }
        if minmax:
            acc["min"] = [round(float(x), 6) for x in array.min(0)]
            acc["max"] = [round(float(x), 6) for x in array.max(0)]
        accessors.append(acc)
        return len(accessors) - 1

    for node in nodes:
        mesh: Mesh = (
            node["mesh"] if node["mesh"].normals is not None else node["mesh"].with_normals()
        )
        pos = add(np.round(mesh.vertices, 6).astype(np.float32), 34962, "VEC3", 5126, minmax=True)
        nrm = add(np.round(mesh.normals, 5).astype(np.float32), 34962, "VEC3", 5126)
        idx = add(mesh.faces.astype(np.uint32).reshape(-1), 34963, "SCALAR", 5125)
        color = list(node.get("color", (0.8, 0.8, 0.8)))
        materials.append({
            "name": node["name"],
            "pbrMetallicRoughness": {"baseColorFactor": [*color[:3], color[3] if len(color) > 3 else 1.0],
                                     "metallicFactor": node.get("metallic", 0.0), "roughnessFactor": node.get("roughness", 0.6)},
        })  # fmt: skip
        meshes.append({"name": node["name"], "primitives": [{"attributes": {"POSITION": pos, "NORMAL": nrm}, "indices": idx,
                                                            "material": len(materials) - 1}]})  # fmt: skip
        gl_nodes.append(
            {"name": node["name"], "mesh": len(meshes) - 1, "extras": clean(node.get("extras", {}))}
        )
    scene_nodes = list(range(len(gl_nodes)))
    animations = []
    if animation:

        def plain(array: np.ndarray, kind: str, minmax: bool = False) -> int:
            i = add(array.astype(np.float32), 34962, kind, 5126, minmax=minmax)
            del views[accessors[i]["bufferView"]]["target"]  # animation data is not vertex data
            return i

        times = plain(np.round(np.asarray(animation["times"], dtype=float), 6), "SCALAR")
        t = np.asarray(animation["times"], dtype=float)
        accessors[times]["min"], accessors[times]["max"] = (
            [round(float(t.min()), 6)],
            [round(float(t.max()), 6)],
        )
        samplers, channels = [], []
        for i, node in enumerate(gl_nodes):
            for path, kind, values in (
                ("translation", "VEC3", animation["translation"].get(node["name"])),
                ("rotation", "VEC4", animation["rotation"].get(node["name"])),
            ):
                if values is None:
                    continue
                data = np.round(
                    quaternions(values) if path == "rotation" else np.asarray(values, dtype=float),
                    6,
                )
                node[path] = [float(x) for x in data[0]]
                samplers.append(
                    {"input": times, "output": plain(data, kind), "interpolation": "LINEAR"}
                )
                channels.append({"sampler": len(samplers) - 1, "target": {"node": i, "path": path}})
        animations.append(
            {"name": animation.get("name", "cycle"), "samplers": samplers, "channels": channels}
        )
        gl_nodes.append({"name": "world", "children": scene_nodes, "rotation": list(Z_UP_TO_Y_UP)})
        scene_nodes = [len(gl_nodes) - 1]
    while len(buffer) % 4:
        buffer.append(0)
    doc = {
        "asset": {"version": "2.0", "generator": "junkyard-biomimicry", "extras": clean(meta or {})},
        "scene": 0, "scenes": [{"nodes": scene_nodes}], "nodes": gl_nodes, "meshes": meshes,
        "materials": materials, "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(buffer)}],
    }  # fmt: skip
    if animations:
        doc["animations"] = animations
    text = json.dumps(doc, separators=(",", ":"), sort_keys=True).encode()
    text += b" " * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(buffer)
    return b"".join([struct.pack("<4sII", b"glTF", 2, total), struct.pack("<I4s", len(text), b"JSON"), text,
                     struct.pack("<I4s", len(buffer), b"BIN\x00"), bytes(buffer)])  # fmt: skip


def read(data: bytes) -> tuple[dict, list[dict]]:
    """The JSON document and, per node, its name, extras, vertices and faces."""
    magic, version, _ = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError("not a binary glTF 2 file")
    jlen, _ = struct.unpack_from("<I4s", data, 12)
    doc = json.loads(data[20 : 20 + jlen])
    blen, _ = struct.unpack_from("<I4s", data, 20 + jlen)
    blob = data[28 + jlen : 28 + jlen + blen]

    def accessor(i: int, dtype, width: int) -> np.ndarray:
        acc = doc["accessors"][i]
        view = doc["bufferViews"][acc["bufferView"]]
        arr = np.frombuffer(
            blob, dtype=dtype, count=acc["count"] * width, offset=view["byteOffset"]
        )
        return arr.reshape(-1, width) if width > 1 else arr

    out = []
    for node in doc["nodes"]:
        if "mesh" not in node:
            continue
        prim = doc["meshes"][node["mesh"]]["primitives"][0]
        out.append({"name": node["name"], "extras": node.get("extras", {}),
                    "vertices": accessor(prim["attributes"]["POSITION"], np.float32, 3),
                    "faces": accessor(prim["indices"], np.uint32, 1).reshape(-1, 3)})  # fmt: skip
    return doc, out
