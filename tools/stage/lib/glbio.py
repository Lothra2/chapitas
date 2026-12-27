"""Minimal, dependency free GLB (glTF 2.0 binary) writer driven by numpy arrays.

Input geometry is in Blender space (Z up); the writer converts to glTF space (Y up): (x, y, z) -> (x, z, -y),
flips the V texture coordinate (internal convention is v-up) and embeds textures as they are on disk
(WebP -> EXT_texture_webp, JPEG / PNG -> core).
"""
import json, os, struct
import numpy as np


def _pad4(b, fill=b"\x00"):
    r = (-len(b)) % 4
    return b + fill * r


class GLB:
    def __init__(self, generator="chapitas stage pipeline"):
        self.j = dict(asset=dict(version="2.0", generator=generator), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[],
                      materials=[], accessors=[], bufferViews=[], buffers=[dict(byteLength=0)], samplers=[], textures=[], images=[])
        self.bin = bytearray()
        self.ext_used = set()
        self._img = {}
        self._tex = {}
        self._mat = {}
        self._samp = {}

    # ------------------------------------------------------------------ low level
    def _view(self, data, target=None, stride=None):
        while len(self.bin) % 4:
            self.bin.append(0)
        off = len(self.bin)
        self.bin += data
        v = dict(buffer=0, byteOffset=off, byteLength=len(data))
        if target: v["target"] = target
        if stride: v["byteStride"] = stride
        self.j["bufferViews"].append(v)
        return len(self.j["bufferViews"]) - 1

    def _acc(self, arr, ctype, typ, normalized=False, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        comp = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}[ctype]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[typ]
        stride = comp * ncomp
        data = arr.tobytes()
        if target == 34962 and stride % 4:
            # pad each element to a 4 byte boundary
            pad = (-stride) % 4
            a2 = np.zeros((len(arr), stride + pad), np.uint8)
            a2[:, :stride] = np.frombuffer(data, np.uint8).reshape(len(arr), stride)
            data = a2.tobytes(); stride += pad
        bv = self._view(data, target, stride if target == 34962 else None)
        a = dict(bufferView=bv, componentType=ctype, count=int(len(arr)), type=typ)
        if normalized: a["normalized"] = True
        if minmax:
            a["min"] = [float(x) for x in arr.reshape(len(arr), -1).min(0)]
            a["max"] = [float(x) for x in arr.reshape(len(arr), -1).max(0)]
        self.j["accessors"].append(a)
        return len(self.j["accessors"]) - 1

    # ------------------------------------------------------------------ textures / materials
    def sampler(self, wrap=10497, minf=9987, magf=9729):
        k = (wrap, minf, magf)
        if k not in self._samp:
            self.j["samplers"].append(dict(wrapS=wrap, wrapT=wrap, minFilter=minf, magFilter=magf))
            self._samp[k] = len(self.j["samplers"]) - 1
        return self._samp[k]

    def texture(self, path, clamp=False):
        k = (os.path.abspath(path), clamp)
        if k in self._tex:
            return self._tex[k]
        ap = os.path.abspath(path)
        if ap not in self._img:
            with open(ap, "rb") as f:
                data = f.read()
            ext = os.path.splitext(ap)[1].lower()
            mime = {".webp": "image/webp", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}[ext]
            bv = self._view(data)
            self.j["images"].append(dict(bufferView=bv, mimeType=mime, name=os.path.splitext(os.path.basename(ap))[0]))
            self._img[ap] = (len(self.j["images"]) - 1, mime)
        ii, mime = self._img[ap]
        t = dict(sampler=self.sampler(33071 if clamp else 10497), name=self.j["images"][ii]["name"])
        if mime == "image/webp":
            t["extensions"] = dict(EXT_texture_webp=dict(source=ii))
            self.ext_used.add("EXT_texture_webp")
        else:
            t["source"] = ii
        self.j["textures"].append(t)
        self._tex[k] = len(self.j["textures"]) - 1
        return self._tex[k]

    def material(self, name, m, texdir=""):
        """m: dict from matlib. Returns material index."""
        if name in self._mat:
            return self._mat[name]
        tp = lambda f: f if os.path.isabs(f) else os.path.join(texdir, f)
        clamp = bool(m.get("clamp"))
        pbr = dict(baseColorFactor=[float(x) for x in m.get("base", (1, 1, 1, 1))], metallicFactor=float(m.get("metal", 0.0)), roughnessFactor=float(m.get("rough", 1.0)))
        g = dict(name=name, pbrMetallicRoughness=pbr)
        if m.get("base_tex"):
            pbr["baseColorTexture"] = dict(index=self.texture(tp(m["base_tex"]), clamp))
        if m.get("orm_tex"):
            ti = self.texture(tp(m["orm_tex"]), clamp)
            pbr["metallicRoughnessTexture"] = dict(index=ti)
            if m.get("use_ao", True):
                g["occlusionTexture"] = dict(index=ti, strength=float(m.get("ao_strength", 1.0)))
        if m.get("nrm_tex"):
            g["normalTexture"] = dict(index=self.texture(tp(m["nrm_tex"]), clamp), scale=float(m.get("nrm_scale", 1.0)))
        em = m.get("emissive")
        if em is not None and max(em) > 0:
            s = float(m.get("emissive_strength", 1.0))
            g["emissiveFactor"] = [float(min(x, 1.0)) for x in em]
            if s != 1.0:
                g.setdefault("extensions", {})["KHR_materials_emissive_strength"] = dict(emissiveStrength=s)
                self.ext_used.add("KHR_materials_emissive_strength")
            if m.get("emissive_tex"):
                g["emissiveTexture"] = dict(index=self.texture(tp(m["emissive_tex"]), clamp))
        a = m.get("alpha", "OPAQUE")
        if a != "OPAQUE":
            g["alphaMode"] = a
            if a == "MASK":
                g["alphaCutoff"] = float(m.get("cutoff", 0.5))
        if m.get("double"):
            g["doubleSided"] = True
        if m.get("unlit"):
            g.setdefault("extensions", {})["KHR_materials_unlit"] = {}
            self.ext_used.add("KHR_materials_unlit")
        if m.get("clearcoat"):
            g.setdefault("extensions", {})["KHR_materials_clearcoat"] = dict(clearcoatFactor=float(m["clearcoat"]), clearcoatRoughnessFactor=float(m.get("clearcoat_rough", 0.1)))
            self.ext_used.add("KHR_materials_clearcoat")
        if m.get("extras"):
            g["extras"] = m["extras"]
        self.j["materials"].append(g)
        self._mat[name] = len(self.j["materials"]) - 1
        return self._mat[name]

    # ------------------------------------------------------------------ geometry
    def add_mesh(self, name, P, T, N=None, UV=None, UV1=None, COL=None, material=None, extras=None, parent=None,
                 quant_normals=True, quant_uv1=True, translation=None, mesh_name=None, TAN=None):
        """P/N in Blender space. UV/UV1 v-up. Returns node index."""
        P = np.asarray(P, np.float64); T = np.asarray(T, np.int64)
        conv = lambda A: np.stack([A[:, 0], A[:, 2], -A[:, 1]], 1)
        attrs = {}
        Pg = conv(P).astype(np.float32)
        attrs["POSITION"] = self._acc(Pg, 5126, "VEC3", target=34962, minmax=True)
        if N is not None:
            Ng = conv(np.asarray(N, np.float64))
            if quant_normals:
                q = np.clip(np.round(Ng * 127.0), -127, 127).astype(np.int8)
                attrs["NORMAL"] = self._acc(q, 5120, "VEC3", normalized=True, target=34962)
                self.ext_used.add("KHR_mesh_quantization")
            else:
                attrs["NORMAL"] = self._acc(Ng.astype(np.float32), 5126, "VEC3", target=34962)
        if TAN is not None:
            TAN = np.asarray(TAN, np.float64)
            tg = np.concatenate([conv(TAN[:, :3]), TAN[:, 3:4]], 1).astype(np.float32)
            attrs["TANGENT"] = self._acc(tg, 5126, "VEC4", target=34962)
        if UV is not None:
            uv = np.asarray(UV, np.float64).copy(); uv[:, 1] = 1.0 - uv[:, 1]
            attrs["TEXCOORD_0"] = self._acc(uv.astype(np.float32), 5126, "VEC2", target=34962)
        if UV1 is not None:
            uv = np.asarray(UV1, np.float64).copy(); uv[:, 1] = 1.0 - uv[:, 1]
            if quant_uv1:
                q = np.clip(np.round(uv * 65535.0), 0, 65535).astype(np.uint16)
                attrs["TEXCOORD_1"] = self._acc(q, 5123, "VEC2", normalized=True, target=34962)
                self.ext_used.add("KHR_mesh_quantization")
            else:
                attrs["TEXCOORD_1"] = self._acc(uv.astype(np.float32), 5126, "VEC2", target=34962)
        if COL is not None:
            q = np.clip(np.round(np.asarray(COL) * 255.0), 0, 255).astype(np.uint8)
            attrs["COLOR_0"] = self._acc(q, 5121, "VEC4", normalized=True, target=34962)
        if len(P) < 65536:
            idx = self._acc(T.reshape(-1).astype(np.uint16), 5123, "SCALAR", target=34963)
        else:
            idx = self._acc(T.reshape(-1).astype(np.uint32), 5125, "SCALAR", target=34963)
        prim = dict(attributes=attrs, indices=idx, mode=4)
        if material is not None:
            prim["material"] = material
        self.j["meshes"].append(dict(name=mesh_name or name, primitives=[prim]))
        node = dict(name=name, mesh=len(self.j["meshes"]) - 1)
        if extras:
            node["extras"] = extras
        if translation is not None:
            node["translation"] = [float(translation[0]), float(translation[2]), float(-translation[1])]
        return self._add_node(node, parent)

    def add_empty(self, name, extras=None, parent=None, translation=None):
        node = dict(name=name)
        if extras: node["extras"] = extras
        if translation is not None:
            node["translation"] = [float(translation[0]), float(translation[2]), float(-translation[1])]
        return self._add_node(node, parent)

    def _add_node(self, node, parent):
        self.j["nodes"].append(node)
        i = len(self.j["nodes"]) - 1
        if parent is None:
            self.j["scenes"][0]["nodes"].append(i)
        else:
            self.j["nodes"][parent].setdefault("children", []).append(i)
        return i

    # ------------------------------------------------------------------ output
    def save(self, path, scene_extras=None):
        j = self.j
        if scene_extras:
            j["scenes"][0]["extras"] = scene_extras
        for k in ("materials", "textures", "images", "samplers", "meshes", "accessors", "bufferViews"):
            if not j[k]:
                del j[k]
        if self.ext_used:
            j["extensionsUsed"] = sorted(self.ext_used)
            req = [e for e in self.ext_used if e in ("KHR_mesh_quantization", "EXT_texture_webp")]
            if req:
                j["extensionsRequired"] = sorted(req)
        binb = _pad4(bytes(self.bin))
        j["buffers"][0]["byteLength"] = len(binb)
        js = _pad4(json.dumps(j, separators=(",", ":")).encode("utf-8"), b" ")
        total = 12 + 8 + len(js) + 8 + len(binb)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, total))
            f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
            f.write(struct.pack("<II", len(binb), 0x004E4942)); f.write(binb)
        return total


def read_glb_json(path):
    with open(path, "rb") as f:
        magic, ver, total = struct.unpack("<III", f.read(12))
        ln, typ = struct.unpack("<II", f.read(8))
        return json.loads(f.read(ln).decode("utf-8"))
