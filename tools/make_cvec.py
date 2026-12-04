"""Write a control-vector GGUF (llama.cpp's format, read by Strata) from the directions extract_dirs.py saved.

Each edited layer's projection A_l = B_l C_l B_l^T has two orthogonal directions (the eigenvectors of C_l),
with strengths 1.75 and 1.50 for SC117's file. A control vector holds one direction per layer, and in
project mode the engine uses its unit direction and takes its length as the strength:
    h -= |d| (h . d/|d|) d/|d|

    python make_cvec.py DIRECTIONS.npz {1|2} SCALE OUT.gguf
      1: the stronger direction of each layer (1.75 in SC117's edit) - the shipped qwen4-35b-cvec.gguf
      2: the other one (1.50)                                         - qwen4-35b-cvec-dir2.gguf
      SCALE: the length written (1.0 = remove the component entirely)
Needs numpy and llama.cpp's gguf-py (pip install gguf).
"""
import sys

import numpy as np
import gguf


def main(npz, which, scale, out):
    z = np.load(npz)
    layers = sorted(int(k[1:]) for k in z.files if k.startswith("B"))
    w = gguf.GGUFWriter(out, "controlvector")
    w.add_string("controlvector.model_hint", "qwen4exp")
    w.add_uint32("controlvector.layer_count", 40)
    for layer in layers:
        B, C = z[f"B{layer}"], z[f"C{layer}"]
        _, V = np.linalg.eigh((C + C.T) / 2)         # ascending eigenvalues: column 1 is the stronger direction
        v = B @ V[:, 1 if which == "1" else 0]
        w.add_tensor(f"direction.{layer}", (v / np.linalg.norm(v) * float(scale)).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out}: layers {layers[0]}..{layers[-1]}")


if __name__ == "__main__":
    main(*sys.argv[1:])
