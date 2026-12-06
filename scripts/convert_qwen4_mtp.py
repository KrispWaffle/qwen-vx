#!/usr/bin/env python3
"""Extract and quantize Qwen4-35B-A3B's built-in 1-layer MTP head into a standalone VXW v3 file.

Reads only the safetensors shards containing `mtp.*` tensors from a Hugging Face Qwen4 checkpoint
and writes a standalone Q4_0 VXW v3 file loadable by `load_qwen4_mtp_weights` in `src/weights.vx`.
"""
import argparse
import json
import os
import struct
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen_weights as qw


def load_mtp_tensors(model_dir):
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    wmap = json.load(open(idx_path))["weight_map"]
    mtp_keys = [k for k in wmap if k.startswith("mtp.")]
    shards = sorted(set(wmap[k] for k in mtp_keys))
    out = {}
    for s in shards:
        spath = os.path.join(model_dir, s)
        with open(spath, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            base = 8 + hlen
            for k in mtp_keys:
                if wmap[k] != s:
                    continue
                info = hdr[k]
                off0, off1 = info["data_offsets"]
                f.seek(base + off0)
                raw = f.read(off1 - off0)
                dt = info["dtype"]
                shape = tuple(info["shape"])
                if dt == "BF16":
                    out[k] = ("bf16", np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy())
                elif dt == "F32":
                    out[k] = ("f32", np.frombuffer(raw, dtype=np.float32).reshape(shape).copy())
                elif dt == "F8_E4M3":
                    out[k] = ("f8e4m3", np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy())
                else:
                    raise ValueError(f"Unsupported dtype {dt} for {k}")
    return out


_E4M3_LUT = None


def e4m3_lut():
    global _E4M3_LUT
    if _E4M3_LUT is None:
        lut = np.zeros(256, dtype=np.float32)
        for b in range(256):
            s = -1.0 if (b & 0x80) else 1.0
            e = (b >> 3) & 0x0F
            m = b & 0x07
            if e == 0:
                v = (m / 8.0) * (2.0 ** -6)
            elif e == 15 and m == 7:
                v = 0.0
            else:
                v = (1.0 + m / 8.0) * (2.0 ** (e - 7))
            lut[b] = s * v
        _E4M3_LUT = lut
    return _E4M3_LUT


def fp8_block_to_f32(codes_u8, scale_f32, block=128):
    # Dequantize F8_E4M3 matrix [rows, cols] with block-wise [rows//128, cols//128] f32 scale_inv.
    lut = e4m3_lut()
    vals = lut[codes_u8]
    rows, cols = vals.shape
    rb = (rows + block - 1) // block
    cb = (cols + block - 1) // block
    assert scale_f32.shape == (rb, cb), f"scale shape {scale_f32.shape} != {(rb, cb)}"
    s_rep = np.repeat(np.repeat(scale_f32, block, axis=0), block, axis=1)[:rows, :cols]
    return vals * s_rep


def one_plus(entry):
    return ("f32", qw.as_f32(entry) + np.float32(1.0))


def pack_q4_pair(name, arr_entry):
    dt, arr = arr_entry
    codes, scales = qw.quantize_q4_0(arr, dtype=dt)
    return [
        (name, "u4", arr.shape, codes),
        (name + ".scale", "f16", scales.shape, scales),
    ]


def write_custom_vxw(path, config, entries):
    """Write an arbitrary ordered list of (name, dtype, logical_shape, array) into a VXW v3 file."""
    version = 3
    fields = qw.CONFIG_INTS[: qw.CONFIG_INT_SLOTS[version]]
    data_start = -(-(qw.TABLE_OFFSET + qw.ENTRY_BYTES * len(entries)) // qw.ALIGNMENT) * qw.ALIGNMENT
    header = bytearray(data_start)
    words = [version, len(entries), qw.ALIGNMENT, qw.TABLE_OFFSET]
    words += [int(config.get(field, 0)) for field in fields]
    words += [0] * (qw.CONFIG_INT_SLOTS[version] - len(fields))
    header[0:8] = qw.MAGIC
    struct.pack_into(f"<{len(words)}q", header, 8, *words)
    struct.pack_into("<2d", header, 8 * (5 + qw.CONFIG_INT_SLOTS[version]), config["rope_theta"], config["rms_norm_eps"])

    offset = data_start
    with open(path, "wb") as out:
        out.seek(data_start)
        for index, (name, dtype, shape, array) in enumerate(entries):
            exp_shape = qw.storage_shape(dtype, shape)
            assert tuple(array.shape) == exp_shape, f"{name}: storage {array.shape} != {exp_shape}"
            assert array.dtype == qw.STORAGE[dtype], f"{name}: dtype {array.dtype} != {qw.STORAGE[dtype]}"
            nbytes = int(np.prod(shape)) * qw.DTYPE_BITS[dtype] // 8
            dims = list(shape) + [0] * (4 - len(shape))
            ename = name.encode("ascii").ljust(64, b"\0")
            assert len(ename) == 64
            struct.pack_into(
                "<64s8q", header, qw.TABLE_OFFSET + index * qw.ENTRY_BYTES,
                ename, qw.DTYPE_CODES[dtype], len(shape), *dims, offset, nbytes,
            )
            data = np.ascontiguousarray(array).tobytes()
            assert len(data) == nbytes, f"{name}: {len(data)} != {nbytes}"
            out.write(data)
            pad = (-nbytes) % qw.ALIGNMENT
            if pad:
                out.write(b"\0" * pad)
            offset += nbytes + pad
        out.seek(0)
        out.write(header)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("output")
    args = ap.parse_args()

    cfg = qw.config_from_hugging_face(args.model_dir)
    cfg = dict(cfg)
    cfg["weight_format"] = qw.WEIGHT_FORMATS["q4_0"]
    cfg["num_layers"] = 1
    cfg["full_attention_interval"] = 1
    cfg["mtp_layers"] = 1
    cfg["ple_layer_idx"] = -1

    print(f"Loading MTP tensors from {args.model_dir}...", flush=True)
    hf = load_mtp_tensors(args.model_dir)
    print(f"Loaded {len(hf)} MTP tensors.", flush=True)

    entries = []
    # 1. MTP input norms & projections
    dt, a = one_plus(hf["mtp.pre_fc_norm_embedding.weight"])
    entries.append(("mtp.embed_norm", dt, a.shape, a))
    dt, a = one_plus(hf["mtp.pre_fc_norm_hidden.weight"])
    entries.append(("mtp.hidden_norm", dt, a.shape, a))
    entries += pack_q4_pair("mtp.fc_emb", hf["mtp.fc_embedding.weight"])
    entries += pack_q4_pair("mtp.fc_hid", hf["mtp.fc_hidden.weight"])

    # 2. MTP final hyper-connection mixer (no inject)
    dt, a = one_plus(hf["mtp.hyper_connection_mixer.hc_norm.weight"])
    entries.append(("mtp.final_hc_norm", dt, a.shape, a))
    entries += pack_q4_pair("mtp.final_hc_down", hf["mtp.hyper_connection_mixer.input_mix_weight_down.weight"])
    entries += pack_q4_pair("mtp.final_hc_up", hf["mtp.hyper_connection_mixer.input_mix_weight_up.weight"])

    # 3. Single Qwen4 full-attention + MoE layer (layers.0.*)
    src = "mtp.layers.0."
    # attn_hc
    dt, a = one_plus(hf[src + "attn_hyper_connection.hc_norm.weight"])
    entries.append(("layers.0.attn_hc_norm", dt, a.shape, a))
    entries += pack_q4_pair("layers.0.attn_hc_down", hf[src + "attn_hyper_connection.input_mix_weight_down.weight"])
    entries += pack_q4_pair("layers.0.attn_hc_up", hf[src + "attn_hyper_connection.input_mix_weight_up.weight"])
    dt, a = hf[src + "attn_hyper_connection.block_inject_weight.weight"]
    entries.append(("layers.0.attn_hc_inject", dt, a.shape, a))

    # full attention: qkv = [q, k, v, gate] matching convert.py full_attention()
    attn = src + "self_attn."
    q_heads = cfg["num_q_heads"]
    head_dim = cfg["head_dim"]
    q_dt, q_gate = hf[attn + "q_proj.weight"]
    q_gate = q_gate.reshape(q_heads, 2, head_dim, -1)
    q_only = q_gate[:, 0].reshape(q_heads * head_dim, -1)
    gate = q_gate[:, 1].reshape(q_heads * head_dim, -1)
    k_dt, k_w = hf[attn + "k_proj.weight"]
    v_dt, v_w = hf[attn + "v_proj.weight"]
    assert q_dt == k_dt == v_dt == "bf16"
    qkv = np.concatenate([q_only, k_w, v_w, gate], axis=0)
    entries += pack_q4_pair("layers.0.qkv", ("bf16", qkv))
    dt, a = one_plus(hf[attn + "q_norm.weight"])
    entries.append(("layers.0.q_norm", dt, a.shape, a))
    dt, a = one_plus(hf[attn + "k_norm.weight"])
    entries.append(("layers.0.k_norm", dt, a.shape, a))
    entries += pack_q4_pair("layers.0.attn_out", hf[attn + "o_proj.weight"])
    entries += pack_q4_pair("layers.0.idx_qk", hf[attn + "indexer.index_qk_proj.weight"])
    dt, a = one_plus(hf[attn + "indexer.q_layernorm.weight"])
    entries.append(("layers.0.idx_q_norm", dt, a.shape, a))
    dt, a = one_plus(hf[attn + "indexer.k_layernorm.weight"])
    entries.append(("layers.0.idx_k_norm", dt, a.shape, a))

    # mlp_hc
    dt, a = one_plus(hf[src + "mlp_hyper_connection.hc_norm.weight"])
    entries.append(("layers.0.mlp_hc_norm", dt, a.shape, a))
    entries += pack_q4_pair("layers.0.mlp_hc_down", hf[src + "mlp_hyper_connection.input_mix_weight_down.weight"])
    entries += pack_q4_pair("layers.0.mlp_hc_up", hf[src + "mlp_hyper_connection.input_mix_weight_up.weight"])
    dt, a = hf[src + "mlp_hyper_connection.block_inject_weight.weight"]
    entries.append(("layers.0.mlp_hc_inject", dt, a.shape, a))

    # router = [gate; shared_expert_gate] (bf16 [257, 2048])
    r_dt, r_w = hf[src + "mlp.gate.weight"]
    sg_dt, sg_w = hf[src + "mlp.shared_expert_gate.weight"]
    assert r_dt == sg_dt == "bf16"
    router = np.concatenate([r_w, sg_w], axis=0)
    entries.append(("layers.0.router", "bf16", router.shape, router))

    # 256 FP8 block-scaled experts -> f32 -> Q4_0
    n_exp = cfg["num_experts"]
    inter = cfg["moe_intermediate_size"]
    hidden = cfg["hidden_size"]
    print(f"Quantizing {n_exp} MTP experts to Q4_0...", flush=True)
    gu_all = np.empty((n_exp * 2 * inter, hidden), dtype=np.float32)
    dn_all = np.empty((n_exp * hidden, inter), dtype=np.float32)
    for e in range(n_exp):
        ep = f"{src}mlp.experts.{e}."
        g_w = fp8_block_to_f32(hf[ep + "gate_proj.weight"][1], hf[ep + "gate_proj.weight_scale_inv"][1])
        u_w = fp8_block_to_f32(hf[ep + "up_proj.weight"][1], hf[ep + "up_proj.weight_scale_inv"][1])
        d_w = fp8_block_to_f32(hf[ep + "down_proj.weight"][1], hf[ep + "down_proj.weight_scale_inv"][1])
        gu_all[e * 2 * inter : (e * 2 + 1) * inter] = g_w
        gu_all[(e * 2 + 1) * inter : (e * 2 + 2) * inter] = u_w
        dn_all[e * hidden : (e + 1) * hidden] = d_w
    entries += pack_q4_pair("layers.0.experts_gate_up", ("f32", gu_all))
    del gu_all
    entries += pack_q4_pair("layers.0.experts_down", ("f32", dn_all))
    del dn_all

    # shared expert
    sh_g = hf[src + "mlp.shared_expert.gate_proj.weight"][1]
    sh_u = hf[src + "mlp.shared_expert.up_proj.weight"][1]
    entries += pack_q4_pair("layers.0.shared_gate_up", ("bf16", np.concatenate([sh_g, sh_u], axis=0)))
    entries += pack_q4_pair("layers.0.shared_down", hf[src + "mlp.shared_expert.down_proj.weight"])

    print(f"Writing {len(entries)} tensors to {args.output}...", flush=True)
    write_custom_vxw(args.output, cfg, entries)
    sz = os.path.getsize(args.output)
    print(f"Done: {args.output} ({sz / 1048576:.1f} MiB)")


if __name__ == "__main__":
    main()
