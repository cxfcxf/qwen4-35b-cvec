"""Recover the per-layer refusal projection from an abliterated GGUF, without downloading it.

SC117's abliteration of Qwen4-35B-A3B edits the residual-stream writers of layers 8-33 as
    W' = (I - A_l) W,    A_l = B_l C_l B_l^T    (B_l: 2048 x 2 orthonormal, C_l: 2 x 2)
so the difference W - W' of an edited writer has its column space inside span(B_l).  B_l and C_l are fitted on
the attention writer (attn_output / ssm_out).  The shared expert's writer is edited along related but different
directions, so the fit leaves most of its difference unexplained (the last printed column).

This script reads the abliterated file's GGUF header with HTTP range requests, downloads only the small
Q8_0 writers of each layer (attn_output / ssm_out and ffn_down_shexp, about 10 MB a layer), dequantizes
them and the same tensors of the official file, and fits A_l:
  * B_l: the top-2 left singular vectors of (W - W') of the 4096 -> 2048 writer
  * C_l: least squares of B^T (W - W') = C B^T W
It prints, per layer, the relative size of the edit, the singular values and how much of each writer's
difference A_l W leaves unexplained, and saves B_l and C_l to an .npz.

    python extract_dirs.py OFFICIAL.gguf OUT.npz [ABLITERATED_URL]

OFFICIAL.gguf is the first shard of unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_M (or any file holding the same
tensors). Needs numpy and llama.cpp's gguf-py (pip install gguf).
"""
import struct
import sys
import urllib.request

import numpy as np
import gguf
from gguf.quants import dequantize

DEFAULT_URL = ("https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/main/UD-Q4_K_M/"
               "Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf")


class RemoteGGUF:
    """The header and single tensors of a GGUF file on an HTTP server that honours Range requests."""
    SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def __init__(self, url):
        self.url, self.buf, self.p = url, b"", 0
        assert self._take(4) == b"GGUF", "not a GGUF file"
        self._u32()
        n_tensors, n_kv = self._u64(), self._u64()
        align = 32
        for _ in range(n_kv):
            key, typ = self._str(), self._u32()
            val = self._value(typ)
            if key == "general.alignment" and isinstance(val, int):
                align = val
        self.tensors = {}
        for _ in range(n_tensors):
            name = self._str()
            dims = [self._u64() for _ in range(self._u32())]
            typ, off = self._u32(), self._u64()
            self.tensors[name] = (dims, typ, off)
        self.data_start = (self.p + align - 1) // align * align

    def _range(self, start, n):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{start + n - 1}",
                                                        "User-Agent": "gguf-range-reader"})
        return urllib.request.urlopen(req, timeout=120).read()

    def _take(self, n):
        while self.p + n > len(self.buf):
            self.buf += self._range(len(self.buf), max(8 << 20, n))
        v = self.buf[self.p:self.p + n]
        self.p += n
        return v

    def _u32(self):
        return struct.unpack("<I", self._take(4))[0]

    def _u64(self):
        return struct.unpack("<Q", self._take(8))[0]

    def _str(self):
        return self._take(self._u64()).decode("utf-8", "replace")

    def _value(self, typ):
        if typ == 8:
            return self._str()
        if typ == 9:
            et, n = self._u32(), self._u64()
            for _ in range(n):
                self._value(et)
            return None
        return int.from_bytes(self._take(self.SZ[typ]), "little")

    def tensor(self, name):
        dims, typ, off = self.tensors[name]
        qt = gguf.GGMLQuantizationType(typ)
        block, size = gguf.GGML_QUANT_SIZES[qt]
        nbytes = int(np.prod(dims)) // block * size
        raw = np.frombuffer(self._range(self.data_start + off, nbytes), dtype=np.uint8)
        return dequantize(raw, qt).reshape(list(reversed(dims))).astype(np.float64)


def main(local_path, out_path, url=DEFAULT_URL):
    remote = RemoteGGUF(url)
    print(f"remote: {len(remote.tensors)} tensors")
    local = {t.name: t for t in gguf.GGUFReader(local_path).tensors}

    def local_tensor(name):
        t = local[name]
        return dequantize(t.data, t.tensor_type).reshape(list(reversed([int(x) for x in t.shape]))).astype(np.float64)

    saved = {}
    n_layers = 1 + max(int(n.split(".")[1]) for n in remote.tensors if n.startswith("blk."))
    for layer in range(n_layers):
        names = [n for n in (f"blk.{layer}.attn_output.weight", f"blk.{layer}.ssm_out.weight",
                             f"blk.{layer}.ffn_down_shexp.weight") if n in remote.tensors and n in local]
        if not names:                                  # e.g. the MTP block (blk.40), absent from a 40-layer trunk
            continue
        W = {n: local_tensor(n) for n in names}
        D = {n: W[n] - remote.tensor(n) for n in names}
        rel = {n: np.linalg.norm(D[n]) / np.linalg.norm(W[n]) for n in names}
        if max(rel.values()) < 1e-9:
            print(f"L{layer:2d} unchanged", flush=True)
            continue
        w = names[0]                                   # the 4096 -> 2048 writer, stored (2048, 4096)
        U, S, _ = np.linalg.svd(D[w], full_matrices=False)
        B = U[:, :2]
        C = (B.T @ D[w]) @ np.linalg.pinv(B.T @ W[w])
        A = B @ C @ B.T
        unexplained = {n: np.linalg.norm(D[n] - A @ W[n]) / np.linalg.norm(D[n]) for n in names}
        eig = np.linalg.eigvalsh((C + C.T) / 2)
        print(f"L{layer:2d} edit " + " ".join(f"{n.split('.')[2]}={rel[n]:.4f}" for n in names)
              + f" | sv {S[0]:.3f} {S[1]:.3f} {S[2]:.4f} | strengths {eig[1]:.3f} {eig[0]:.3f} | unexplained "
              + " ".join(f"{unexplained[n]:.3f}" for n in names), flush=True)
        saved[f"B{layer}"], saved[f"C{layer}"] = B, C
    np.savez(out_path, **saved)
    print(f"saved {len(saved) // 2} layers to {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
