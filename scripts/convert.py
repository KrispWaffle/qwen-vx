#!/usr/bin/env python3
"""Convert a Qwen2, Qwen3 MoE, Qwen3.5 MoE, Qwen4 MoE, or Qwen3.8-Flash-Next model folder from
Hugging Face into the weight file of the Qwen app.

    python3 scripts/convert.py ~/models/Qwen2.5-Coder-0.5B-Instruct qwen-0.5b.vxw
    python3 scripts/convert.py --fp8 ~/models/Qwen2.5-Coder-0.5B-Instruct qwen-0.5b-fp8.vxw
    python3 scripts/convert.py --q4 ~/models/Qwen3-Coder-30B-A3B-Instruct qwen3-30b-q4.vxw
    python3 scripts/convert.py --q4 --importance importance.npz ~/models/Qwen3-Coder-30B-A3B-Instruct qwen3-30b-q4.vxw
    python3 scripts/convert.py --q4 --q6-lm-head ~/models/Qwen3.8-Flash-Next-FP8 qwen38-flash-q4-q6.vxw

The file keeps the bf16 values exactly. Q, K and V of a layer become one matrix with one bias
vector, Q rows first, and gate and up become one matrix, gate rows first, so that one kernel
reads each of them. The experts of a layer become one matrix for gate and up, and one for down.
With --fp8, the weight matrices become f8e4m3 codes with a scale for each block of 128 x 128.
With --q4, they become Q4_0 codes with a scale for each 32 weights of a row, and lm_head becomes
f8e4m3, or 6-bit codes with a scale for each 32 weights of a row with --q6-lm-head. --importance
takes the file of importance.py, and rounds each Q4_0 matrix to the smallest error on the inputs
that matter most. `qwen_weights.py` describes the file.

Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
See LICENSE for license information.
SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""

import argparse
import sys

import numpy as np

import qwen_weights


def joined(parts):
    """Join (dtype name, array) entries along their first axis. They must have one dtype."""
    dtypes = {dtype for dtype, _ in parts}
    assert len(dtypes) == 1, f"cannot join the dtypes {dtypes}"
    return dtypes.pop(), np.concatenate([array for _, array in parts])


def convert(model_dir):
    return convert_tensors(qwen_weights.config_from_hugging_face(model_dir), qwen_weights.read_safetensors(model_dir))


def one_plus(entry):
    """1 + w as f32, for an RMSNorm that multiplies by 1 + w. Each bf16 w gives an exact sum."""
    return "f32", qwen_weights.as_f32(entry) + np.float32(1)


def f32(entry):
    return "f32", qwen_weights.as_f32(entry)


def convert_qwen3_5(config, hf):
    """The tensors of the weight file of an arch 1 model, from the tensors of a Hugging Face
    Qwen3.5 MoE model. The joined matrices are functions, as in `convert_tensors`."""
    src = "model.language_model."
    tensors = {"embed": hf[src + "embed_tokens.weight"], "final_norm": one_plus(hf[src + "norm.weight"])}
    if not config["tied_embeddings"]:
        tensors["lm_head"] = hf["lm_head.weight"]
    for layer in range(config["num_layers"]):
        source = f"{src}layers.{layer}."
        target = f"layers.{layer}."
        tensors[target + "attn_norm"] = one_plus(hf[source + "input_layernorm.weight"])
        if qwen_weights.has_full_attention(config, layer):
            full_attention(config, hf, source, target, tensors)
        else:
            linear = source + "linear_attn."
            parts = [hf[linear + f"in_proj_{p}.weight"] for p in ("qkv", "z", "b", "a")]
            tensors[target + "linear_in"] = lambda parts=parts: joined(parts)
            dtype, conv = hf[linear + "conv1d.weight"]
            tensors[target + "conv"] = f32((dtype, conv.reshape(conv.shape[0], conv.shape[2])))
            tensors[target + "neg_A"] = ("f32", -np.exp(qwen_weights.as_f32(hf[linear + "A_log"])))
            tensors[target + "dt_bias"] = f32(hf[linear + "dt_bias"])
            tensors[target + "linear_norm"] = f32(hf[linear + "norm.weight"])
            tensors[target + "linear_out"] = hf[linear + "out_proj.weight"]
        experts_mlp(config, hf, source, target, tensors)
    if config.get("mtp_layers", 0):
        tensors["mtp.embed_norm"] = one_plus(hf["mtp.pre_fc_norm_embedding.weight"])
        tensors["mtp.hidden_norm"] = one_plus(hf["mtp.pre_fc_norm_hidden.weight"])
        tensors["mtp.fc"] = hf["mtp.fc.weight"]
        tensors["mtp.final_norm"] = one_plus(hf["mtp.norm.weight"])
        source, target = "mtp.layers.0.", "mtp.layers.0."
        tensors[target + "attn_norm"] = one_plus(hf[source + "input_layernorm.weight"])
        full_attention(config, hf, source, target, tensors)
        experts_mlp(config, hf, source, target, tensors)
    return config, tensors


def full_attention(config, hf, source, target, tensors):
    """Adds the tensors of the attention of a layer with full attention: Hugging Face names from
    `source`, names of the weight file from `target`."""
    heads, head_dim, hidden = config["num_q_heads"], config["head_dim"], config["hidden_size"]
    attn = source + "self_attn."
    dtype, q_and_gate = hf[attn + "q_proj.weight"]
    # q_proj gives each head its query rows and then its gate rows.
    q_and_gate = q_and_gate.reshape(heads, 2, head_dim, hidden)
    parts = [(dtype, q_and_gate[:, 0].reshape(heads * head_dim, hidden)), hf[attn + "k_proj.weight"],
             hf[attn + "v_proj.weight"], (dtype, q_and_gate[:, 1].reshape(heads * head_dim, hidden))]
    tensors[target + "qkv"] = lambda parts=parts: joined(parts)
    tensors[target + "q_norm"] = one_plus(hf[attn + "q_norm.weight"])
    tensors[target + "k_norm"] = one_plus(hf[attn + "k_norm.weight"])
    tensors[target + "attn_out"] = hf[attn + "o_proj.weight"]


def experts_mlp(config, hf, source, target, tensors):
    """Adds the tensors of the experts and the shared expert of a layer, as `full_attention`."""
    hidden, experts, moe_inter = config["hidden_size"], config["num_experts"], config["moe_intermediate_size"]
    mlp = source + "mlp."
    tensors[target + "mlp_norm"] = one_plus(hf[source + "post_attention_layernorm.weight"])
    tensors[target + "router"] = joined([hf[mlp + "gate.weight"], hf[mlp + "shared_expert_gate.weight"]])
    # The experts come as one tensor [experts, 2 * inter, hidden], each expert's gate rows and
    # then its up rows, and one [experts, hidden, inter]. Reshapes of a memory map copy nothing.
    dtype, gate_up = hf[mlp + "experts.gate_up_proj"]
    tensors[target + "experts_gate_up"] = (dtype, gate_up.reshape(experts * 2 * moe_inter, hidden))
    dtype, down = hf[mlp + "experts.down_proj"]
    tensors[target + "experts_down"] = (dtype, down.reshape(experts * hidden, moe_inter))
    shared = mlp + "shared_expert."
    parts = [hf[shared + p + "_proj.weight"] for p in ("gate", "up")]
    tensors[target + "shared_gate_up"] = lambda parts=parts: joined(parts)
    tensors[target + "shared_down"] = hf[shared + "down_proj.weight"]


def qwen4_hyper_connection(hf, source, target, tensors, has_inject=True):
    """Adds one Qwen4 hyper-connection (hc_norm, down, up, and optional inject)."""
    tensors[target + "hc_norm"] = one_plus(hf[source + "hc_norm.weight"])
    tensors[target + "hc_down"] = hf[source + "input_mix_weight_down.weight"]
    tensors[target + "hc_up"] = hf[source + "input_mix_weight_up.weight"]
    if has_inject:
        tensors[target + "hc_inject"] = hf[source + "block_inject_weight.weight"]


def qwen4_experts_mlp(config, hf, source, target, tensors):
    """Adds the router, routed experts (stacked BF16 or per-expert FP8), and shared expert of a Qwen4 layer."""
    hidden, experts, moe_inter = config["hidden_size"], config["num_experts"], config["moe_intermediate_size"]
    mlp = source + "mlp."
    tensors[target + "router"] = joined([hf[mlp + "gate.weight"], hf[mlp + "shared_expert_gate.weight"]])
    if mlp + "experts.0.gate_proj.weight" in hf:
        dtype = hf[mlp + "experts.0.gate_proj.weight"][0]
        gu_names = [f"{mlp}experts.{e}.{p}_proj.weight" for e in range(experts) for p in ("gate", "up")]
        tensors[target + "experts_gate_up"] = qwen_weights.StreamedTensor(
            dtype, (experts * 2 * moe_inter, hidden),
            lambda names=gu_names: (hf[n][1] for n in names),
        )
        dn_names = [f"{mlp}experts.{e}.down_proj.weight" for e in range(experts)]
        tensors[target + "experts_down"] = qwen_weights.StreamedTensor(
            dtype, (experts * hidden, moe_inter),
            lambda names=dn_names: (hf[n][1] for n in names),
        )
        if mlp + "experts.0.gate_proj.weight_scale_inv" in hf:
            gu_scales = [f"{mlp}experts.{e}.{p}_proj.weight_scale_inv" for e in range(experts) for p in ("gate", "up")]
            tensors[target + "experts_gate_up.scale"] = lambda names=gu_scales: (
                "f32", np.concatenate([qwen_weights.as_f32(hf[n]) for n in names]),
            )
            dn_scales = [f"{mlp}experts.{e}.down_proj.weight_scale_inv" for e in range(experts)]
            tensors[target + "experts_down.scale"] = lambda names=dn_scales: (
                "f32", np.concatenate([qwen_weights.as_f32(hf[n]) for n in names]),
            )
    else:
        dtype, gate_up = hf[mlp + "experts.gate_up_proj"]
        tensors[target + "experts_gate_up"] = (dtype, gate_up.reshape(experts * 2 * moe_inter, hidden))
        dtype, down = hf[mlp + "experts.down_proj"]
        tensors[target + "experts_down"] = (dtype, down.reshape(experts * hidden, moe_inter))
    shared = mlp + "shared_expert."
    parts = [hf[shared + p + "_proj.weight"] for p in ("gate", "up")]
    tensors[target + "shared_gate_up"] = lambda parts=parts: joined(parts)
    tensors[target + "shared_down"] = hf[shared + "down_proj.weight"]


def convert_qwen4(config, hf):
    """The tensors of the weight file of an arch 2 (Qwen4 MoE) model, from a Hugging Face folder."""
    src = "model.language_model."
    tensors = {"embed": hf[src + "embed_tokens.weight"]}
    if not config["tied_embeddings"]:
        tensors["lm_head"] = hf["lm_head.weight"]
    qwen4_hyper_connection(hf, src + "hyper_connection_mixer.", "final_", tensors, has_inject=False)
    for layer in range(config["num_layers"]):
        source = f"{src}layers.{layer}."
        target = f"layers.{layer}."
        if config.get("ple_layer_idx", -1) == layer:
            ple_src = source + "ple."
            emb_src = ple_src + "ple_embedding."
            tensors[target + "ple.multipliers"] = hf[emb_src + "layer_multipliers"]
            tensors[target + "ple.head_offsets"] = hf[emb_src + "ngram_heads_offsets"]
            tensors[target + "ple.head_vocab_sizes"] = hf[emb_src + "ngram_heads_vocab_sizes"]
            unsharded = emb_src + "ngram_embedding.weight"
            if unsharded in hf:
                tensors[target + "ple.ngram"] = hf[unsharded]
                ple_rows = hf[unsharded][1].shape[0]
            else:
                shards = []
                i = 0
                while f"{emb_src}ngram_embedding.shard_{i}.weight" in hf:
                    shards.append(f"{emb_src}ngram_embedding.shard_{i}.weight")
                    i += 1
                assert shards, f"missing {unsharded} or sharded ngram_embedding weights"
                dtype = hf[shards[0]][0]
                ple_rows = sum(hf[n][1].shape[0] for n in shards)
                ple_hd = hf[shards[0]][1].shape[1]
                tensors[target + "ple.ngram"] = qwen_weights.StreamedTensor(
                    dtype, (ple_rows, ple_hd),
                    lambda names=shards: (hf[n][1] for n in names),
                )
            config = dict(config, ple_vocab_size=ple_rows)
            scale_key = emb_src + "ngram_embedding.weight_scale"
            if scale_key in hf:
                tensors[target + "ple.ngram.scale"] = ("f32", qwen_weights.as_f32(hf[scale_key]).reshape(1))
            else:
                tensors[target + "ple.ngram.scale"] = ("f32", np.array([1.0], dtype=np.float32))
            tensors[target + "ple.key_proj"] = hf[ple_src + "key_proj.weight"]
            tensors[target + "ple.value_proj"] = hf[ple_src + "value_proj.weight"]
            tensors[target + "ple.norm_key"] = one_plus(hf[ple_src + "norm_key.weight"])
            tensors[target + "ple.norm_query"] = one_plus(hf[ple_src + "norm_query.weight"])
            tensors[target + "ple.norm_conv"] = one_plus(hf[ple_src + "norm_conv.weight"])
            dtype, conv = hf[ple_src + "conv1d.weight"]
            tensors[target + "ple.conv"] = f32((dtype, conv.reshape(conv.shape[0], conv.shape[2])))
        qwen4_hyper_connection(hf, source + "attn_hyper_connection.", target + "attn_", tensors, has_inject=True)
        if qwen_weights.has_full_attention(config, layer):
            full_attention(config, hf, source, target, tensors)
            idx = source + "self_attn.indexer."
            tensors[target + "idx_qk"] = hf[idx + "index_qk_proj.weight"]
            tensors[target + "idx_q_norm"] = one_plus(hf[idx + "q_layernorm.weight"])
            tensors[target + "idx_k_norm"] = one_plus(hf[idx + "k_layernorm.weight"])
        else:
            linear = source + "linear_attn."
            parts = [hf[linear + f"in_proj_{p}.weight"] for p in ("qkv", "z", "b", "a")]
            tensors[target + "linear_in"] = lambda parts=parts: joined(parts)
            dtype, conv = hf[linear + "conv1d.weight"]
            tensors[target + "conv"] = f32((dtype, conv.reshape(conv.shape[0], conv.shape[2])))
            tensors[target + "neg_A"] = ("f32", -np.exp(qwen_weights.as_f32(hf[linear + "A_log"])))
            tensors[target + "dt_bias"] = f32(hf[linear + "dt_bias"])
            tensors[target + "linear_norm"] = f32(hf[linear + "norm.weight"])
            tensors[target + "linear_out"] = hf[linear + "out_proj.weight"]
        qwen4_hyper_connection(hf, source + "mlp_hyper_connection.", target + "mlp_", tensors, has_inject=True)
        qwen4_experts_mlp(config, hf, source, target, tensors)
    return config, tensors


def convert_tensors(config, hf):
    """The tensors of the weight file, from a dict of the tensors of a Hugging Face model. The
    matrices of the experts are functions, so that the file joins them when it writes them."""
    if config.get("arch", 0) == qwen_weights.ARCHS["qwen4"]:
        return convert_qwen4(config, hf)
    if config.get("arch", 0):
        return convert_qwen3_5(config, hf)
    tensors = {"embed": hf["model.embed_tokens.weight"], "final_norm": hf["model.norm.weight"]}
    if not config["tied_embeddings"]:
        tensors["lm_head"] = hf["lm_head.weight"]
    for layer in range(config["num_layers"]):
        source = f"model.layers.{layer}."
        target = f"layers.{layer}."
        attn = source + "self_attn."
        tensors[target + "attn_norm"] = hf[source + "input_layernorm.weight"]
        tensors[target + "qkv"] = joined([hf[attn + p + "_proj.weight"] for p in "qkv"])
        if config["qkv_bias"]:
            tensors[target + "qkv_bias"] = joined([hf[attn + p + "_proj.bias"] for p in "qkv"])
        if config["qk_norm"]:
            tensors[target + "q_norm"] = hf[attn + "q_norm.weight"]
            tensors[target + "k_norm"] = hf[attn + "k_norm.weight"]
        tensors[target + "attn_out"] = hf[attn + "o_proj.weight"]
        tensors[target + "mlp_norm"] = hf[source + "post_attention_layernorm.weight"]
        if config["num_experts"]:
            experts = [f"{source}mlp.experts.{e}." for e in range(config["num_experts"])]
            tensors[target + "router"] = hf[source + "mlp.gate.weight"]
            gate_up = [e + p + "_proj.weight" for e in experts for p in ("gate", "up")]
            tensors[target + "experts_gate_up"] = lambda names=gate_up: joined([hf[n] for n in names])
            down = [e + "down_proj.weight" for e in experts]
            tensors[target + "experts_down"] = lambda names=down: joined([hf[n] for n in names])
        else:
            tensors[target + "gate_up"] = joined([hf[source + "mlp." + p + "_proj.weight"] for p in ("gate", "up")])
            tensors[target + "down"] = hf[source + "mlp.down_proj.weight"]
    return config, tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_dir", help="a Hugging Face model folder with config.json and safetensors files")
    parser.add_argument("output", help="the weight file to write")
    weight_format = parser.add_mutually_exclusive_group()
    weight_format.add_argument("--fp8", action="store_true", help="store the weight matrices as f8e4m3 codes")
    weight_format.add_argument("--fp8-moe", action="store_true", help="store only MoE experts and PLE n-grams as f8e4m3, rest bf16")
    weight_format.add_argument("--q4", action="store_true", help="store the weight matrices as Q4_0 codes")
    parser.add_argument("--importance", help="the .npz file of importance.py, which guides the rounding of --q4")
    parser.add_argument("--q6-lm-head", action="store_true", help="with --q4, store lm_head as 6-bit codes, not f8e4m3")
    args = parser.parse_args()
    assert args.importance is None or args.q4, "--importance needs --q4"
    assert not args.q6_lm_head or args.q4, "--q6-lm-head needs --q4"
    importance = None if args.importance is None else dict(np.load(args.importance))
    config, tensors = convert(args.model_dir)
    if args.fp8 or args.fp8_moe or args.q4:
        weight_format = "fp8" if args.fp8 else ("fp8_moe" if args.fp8_moe else ("q4_0_q6" if args.q6_lm_head else "q4_0"))
        if config["weight_format"] != qwen_weights.WEIGHT_FORMATS[weight_format]:
            config, tensors = qwen_weights.quantize(config, tensors, weight_format, importance)
    qwen_weights.write_weight_file(args.output, config, tensors)
    print(f"wrote {args.output}: {len(tensors)} tensors, {config['num_layers']} layers")


if __name__ == "__main__":
    sys.exit(main())
