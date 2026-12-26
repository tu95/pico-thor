#!/usr/bin/env python3
"""
Extract the standalone 421 KiB LoRA-free Rank-2 orthogonal subspace projector
(`abliteration_edit.safetensors`) from OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA.

Why this is 100% lossless and eliminates the 138 MB PEFT LoRA directory:
  OpenUncensored's Qwen4 edit projects out a 2D orthonormal refusal subspace
  V = [u0, u1] in R^{2048 x 2} at strength s = [alpha0, alpha1] (~1.5) from every
  residual writer on layers 8..33:
      W' = (I - sum_{r=0..1} s[r] u_r u_r^T) W
  By linearity across attention, shared expert, and all 256 NVFP4 routed experts,
  pico-qwen4 applies y <- y - sum_r s[r] (u_r^T y) u_r inline inside HC4 residual
  injection registers with 0 LoRA GEMMs, 0 extra kernel launches, and 0 edits to
  native NVFP4 routed expert weights.

Zero third-party dependencies (pure Python 3 standard library).
"""

import argparse
import json
import math
import os
import struct
import sys


def read_safetensors_header(fp):
    raw_len = fp.read(8)
    if len(raw_len) != 8:
        raise ValueError("Invalid safetensors file (truncated 8-byte header length)")
    hlen = struct.unpack("<Q", raw_len)[0]
    hdr = json.loads(fp.read(hlen).decode("utf-8"))
    return hdr, 8 + hlen


def read_tensor_f64(fp, data_offset, entry):
    dtype = entry["dtype"]
    s, e = entry["data_offsets"]
    fp.seek(data_offset + s)
    buf = fp.read(e - s)
    if dtype == "F32":
        cnt = len(buf) // 4
        return [float(x) for x in struct.unpack(f"<{cnt}f", buf)]
    if dtype == "BF16":
        cnt = len(buf) // 2
        u16 = struct.unpack(f"<{cnt}H", buf)
        return [float(struct.unpack("<f", struct.pack("<I", x << 16))[0]) for x in u16]
    raise ValueError(f"Unsupported tensor dtype: {dtype}")


def extract_subspace(src_path: str, dst_path: str) -> None:
    if os.path.isdir(src_path):
        cand = os.path.join(src_path, "adapter_model.safetensors")
        if not os.path.isfile(cand):
            raise FileNotFoundError(f"No adapter_model.safetensors found in {src_path}")
        src_file = cand
    else:
        src_file = src_path

    out_tensors = {}
    edited_layers = []

    with open(src_file, "rb") as fp:
        hdr, data_off = read_safetensors_header(fp)
        for l in range(40):
            pfx = f"base_model.model.model.language_model.layers.{l}."
            k_sh = pfx + "mlp.shared_expert.down_proj.lora_B.weight"
            if k_sh not in hdr:
                pfx = f"model.language_model.layers.{l}."
                k_sh = pfx + "mlp.shared_expert.down_proj.lora_B.weight"
            if k_sh not in hdr:
                continue

            e_sh = hdr[k_sh]
            shape = e_sh["shape"]
            if len(shape) != 2 or shape[0] != 2048 or shape[1] not in (1, 2):
                raise ValueError(f"Unexpected shape {shape} for {k_sh}")
            hidden, rank = shape[0], shape[1]
            h_sh = read_tensor_f64(fp, data_off, e_sh)

            # Verify matching attention output subspace (QSA o_proj or GDN out_proj)
            k_qsa = pfx + "self_attn.o_proj.lora_B.weight"
            k_gdn = pfx + "linear_attn.out_proj.lora_B.weight"
            k_att = k_qsa if k_qsa in hdr else k_gdn
            if k_att not in hdr:
                raise ValueError(f"Missing matching attention lora_B at layer {l}")
            h_att = read_tensor_f64(fp, data_off, hdr[k_att])
            max_diff = max(abs(a - b) for a, b in zip(h_sh, h_att))
            if max_diff > 1e-3:
                raise ValueError(f"Layer {l} attn/mlp subspace mismatch: max_diff={max_diff}")

            ss0 = sum(h_sh[d * rank + 0] ** 2 for d in range(hidden))
            ss1 = sum(h_sh[d * rank + 1] ** 2 for d in range(hidden)) if rank == 2 else 0.0
            dot01 = sum(h_sh[d * rank + 0] * h_sh[d * rank + 1] for d in range(hidden)) if rank == 2 else 0.0
            n0 = math.sqrt(ss0)
            n1 = math.sqrt(ss1)
            if n0 > 1e-6 and n1 > 1e-6:
                cos01 = abs(dot01 / (n0 * n1))
                if cos01 > 1e-2:
                    raise ValueError(f"Layer {l} columns not orthogonal: |cos|={cos01}")

            # Pack V [2048, 2] FP32 (row-major [d, r]) and s [2] FP32 matching exact C++ FP64->FP32 cast
            v_f32 = []
            for d in range(hidden):
                u0 = float(-h_sh[d * rank + 0] / n0) if n0 > 1e-6 else 0.0
                u1 = float(-h_sh[d * rank + 1] / n1) if (rank == 2 and n1 > 1e-6) else 0.0
                v_f32.append(u0)
                v_f32.append(u1)
            s_f32 = [float(n0), float(n1)]

            out_tensors[f"V.layers.{l}.V"] = ("F32", [hidden, 2], struct.pack(f"<{hidden * 2}f", *v_f32))
            out_tensors[f"V.layers.{l}.s"] = ("F32", [2], struct.pack("<2f", *s_f32))
            edited_layers.append(l)

    if not edited_layers:
        raise ValueError(f"No Qwen4 abliteration subspace layers found in {src_file}")

    out_hdr = {
        "__metadata__": {
            "format": "pt",
            "license": "apache-2.0",
            "model": "Qwen4-35B-A3B",
            "recipe": "openuncensored_rank2_s1.5",
            "rank": "2",
            "layers": ",".join(str(x) for x in edited_layers),
            "how": "for each edited layer l and residual writer in {attn, shared_expert, routed_experts}: y' = y - sum_r s[r] (V[:,r]^T y) V[:,r]",
        }
    }
    offset = 0
    payloads = []
    for name in sorted(out_tensors.keys()):
        dtype, shape, raw = out_tensors[name]
        out_hdr[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        payloads.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    with open(dst_path, "wb") as out_fp:
        out_fp.write(struct.pack("<Q", len(hdr_bytes)))
        out_fp.write(hdr_bytes)
        for raw in payloads:
            out_fp.write(raw)

    print(
        f"[extract_qwen4_subspace] Extracted {len(edited_layers)} layers ({edited_layers[0]}..{edited_layers[-1]}, rank=2) "
        f"-> {dst_path} ({os.path.getsize(dst_path) / 1024.0:.1f} KiB)"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract 421 KiB LoRA-free Qwen4 orthogonal subspace safetensors.")
    ap.add_argument("--input", required=True, help="Path to OpenUncensored Qwen4 LoRA dir or adapter_model.safetensors")
    ap.add_argument("--output", required=True, help="Output path for abliteration_edit.safetensors")
    args = ap.parse_args()
    extract_subspace(args.input, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
