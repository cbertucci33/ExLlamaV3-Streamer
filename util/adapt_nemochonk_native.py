"""Adapt a native Mistral NemoChonk checkpoint (params.json + tekken.json) for exllamav3.

Writes config.json, preprocessor_config.json and tensor_aliases.json next to the weights.
The alias map renames native Mistral tensor names to the canonical HF-style keys used by
exllamav3's NemoChonk implementation; tensor data is never copied.
"""
import argparse, json, os, re
from pathlib import Path

def parse_pattern(pattern):
    specs = []
    for i, ch in enumerate(pattern):
        if ch in "M*":
            specs.append({"block": len(specs), "mixer_type": "gdp" if ch == "M" else "sparse_mqa",
                          "mixer_sub": i, "ffn_type": "none", "ffn_sub": None})
        elif ch in "E-":
            if not specs:
                raise ValueError("FFN before mixer")
            specs[-1]["ffn_type"] = "moe" if ch == "E" else "dense"
            specs[-1]["ffn_sub"] = i
        else:
            raise ValueError(ch)
    return specs

def _mtp_shortcut_enabled(params, native_keys = None):
    if params.get("mtp") is not None and "shortcut_moe" in params["mtp"]:
        return bool(params["mtp"]["shortcut_moe"])
    if native_keys is not None:
        return any(k.startswith("mtp_layers.") and "shortcut_moe" in k for k in native_keys)
    return False

def config_from_params(params, native_keys = None):
    v = dict(params["vision_encoder"])
    v["rms_norm_eps"] = 1e-5
    tc = {
        "model_type": "nemochonk_text",
        "hidden_size": params["dim"],
        "intermediate_size": params["hidden_dim"],
        "num_attention_heads": params["n_heads"],
        "num_key_value_heads": params["n_kv_heads"],
        "head_dim": params["head_dim"],
        "rms_norm_eps": params["norm_eps"],
        "tie_word_embeddings": not params.get("tied_embeddings", False),
        "vocab_size": params["vocab_size"],
        "max_position_embeddings": params["max_position_embeddings"],
        "hybrid_layer_pattern": params["hybrid_layer_pattern"],
        "ffn_type": params["ffn_type"],
        "squared_relu_tanh_clamp_scale": params["squared_relu_tanh_clamp_scale"],
        "wide_residual_num_streams": params["residual"]["wide_residual"]["num_residuals"],
        "wide_residual_max_forget": params["residual"]["wide_residual"]["retention"]["max_forget"],
        "gdp_n_qk_heads": params["gdp"]["n_qk_heads"],
        "gdp_n_v_heads": params["gdp"]["n_v_heads"],
        "gdp_qk_head_dim": params["gdp"]["qk_head_dim"],
        "gdp_v_head_dim": params["gdp"]["v_head_dim"],
        "gdp_conv_kernel_size": params["gdp"]["conv_kernel_size"],
        "gdp_num_householder": params["gdp"]["num_householder"],
        "gdp_decay_lower_bound": params["gdp"]["decay"]["lower_bound"],
        "dsa_topk": params["dsa"]["topk"],
        "dsa_n_heads": params["dsa"]["n_heads"],
        "dsa_head_dim": params["dsa"]["head_dim"],
        "dsa_norm_eps": params["dsa"]["norm_eps"],
        "moe_num_experts": params["moe"]["num_experts"],
        "moe_num_experts_per_tok": params["moe"]["num_experts_per_tok"],
        "moe_routed_scale": params["moe"]["routed_scale"],
        "moe_expert_hidden_dim": params["moe"]["expert_hidden_dim"],
        "moe_num_shared_experts": params["moe"]["num_shared_experts"],
        "moe_expert_latent_dim": params["moe"]["expert_latent_dim"],
        "moe_expert_latent_rms_norm": params["moe"]["expert_latent_rms_norm"],
        "moe_router_bias_space": params["moe"].get("router_bias_space", "score"),
        "moe_shortcut_pos1": params["moe"].get("shortcut_moe_pos1", True),
        "mtp_num_hidden_layers": params["mtp"]["n_layers"] if params.get("mtp") else 0,
        "mtp_depth": params["mtp"]["depth"] if params.get("mtp") else 3,
        "mtp_is_moe": params["mtp"].get("is_moe", True) if params.get("mtp") else True,
        # The shortcut MoE reader/pre-norm only exists when the checkpoint carries the tensors
        # (mtp_layers.*.ffn.shortcut_moe_*); params.json may omit the flag. Absence means no shortcut.
        "mtp_shortcut_moe": (_mtp_shortcut_enabled(params, native_keys)) if params.get("mtp") else False,
        "mtp_dsa_topk": params["mtp"]["dsa"]["topk"] if params.get("mtp") else params["dsa"]["topk"],
        "mtp_dsa_n_heads": params["mtp"]["dsa"]["n_heads"] if params.get("mtp") else params["dsa"]["n_heads"],
        "mtp_dsa_head_dim": params["mtp"]["dsa"]["head_dim"] if params.get("mtp") else params["dsa"]["head_dim"],
        "mtp_dsa_norm_eps": params["mtp"]["dsa"]["norm_eps"] if params.get("mtp") else params["dsa"]["norm_eps"],
    }
    return {
        "architectures": ["NemoChonkForConditionalGeneration"],
        "model_type": "nemochonk",
        "tie_word_embeddings": False,
        "spatial_merge_size": v["spatial_merge_size"],
        "image_token_id": v["image_token_id"],
        "image_break_token_id": v["image_break_token_id"],
        "image_end_token_id": v["image_end_token_id"],
        "text_config": tc,
        "vision_config": v,
    }

def attn_subkey_map(rest):
    if rest.startswith("indexer."):
        r = rest[len("indexer."):]
        for a, b in (("q_input_norm", "indexer_q_input_norm"), ("wq_b", "indexer_wq_b"),
                     ("wk", "indexer_wk"), ("k_norm", "indexer_k_norm"),
                     ("weights_proj", "indexer_weights_proj")):
            if r == a or r.startswith(a + "."):
                return b + r[len(a):]
        return None
    for a, b in (("wq.", "q_proj."), ("wk.", "k_proj."), ("wv.", "v_proj."), ("wo.", "o_proj."),
                 ("wo_gate.", "o_gate_proj."), ("w_beta.", "beta_proj."), ("w_decay.", "decay_proj."),
                 ("decay.A_log", "A_log"), ("decay.dt_bias", "dt_bias"),
                 ("q_conv1d.", "q_conv1d."), ("k_conv1d.", "k_conv1d."), ("v_conv1d.", "v_conv1d."),
                 ("o_norm.", "o_norm.")):
        if rest == a[:-1] or rest.startswith(a):
            return b + rest[len(a):] if rest.startswith(a) else b
    if rest.startswith("conv1d."):
        return "conv1d." + rest[len("conv1d."):]
    if rest.startswith("indexer_wq_b.") or rest.startswith("indexer_wk."):
        return rest
    return None

def ffn_subkey_map(spec, rest, native_prefix):
    # MoE native keys are stored directly at the block layer; dense under .ffn.ffn.
    if spec["ffn_type"] == "dense" and rest.startswith("ffn.ffn."):
        r = rest[len("ffn.ffn."):]
        return "ffn." + r
    if spec["ffn_type"] == "moe":
        if rest.startswith("shared_experts.w1."):
            return "ffn.shared_w1." + rest[len("shared_experts.w1."):]
        if rest.startswith("shared_experts.w2."):
            return "ffn.shared_w2." + rest[len("shared_experts.w2."):]
        if rest.startswith("experts."):
            r = rest[len("experts."):]
            return "ffn.experts." + r
        if rest.startswith("routed_expert_") or rest.startswith("shortcut_moe_") or rest == "gate.weight" or rest.startswith("router_biases"):
            return "ffn." + rest
    return None

def map_key(k, params, specs):
    if k == "tok_embeddings.weight":
        return "model.language_model.embed_tokens.weight"
    if k == "norm.weight":
        return "model.language_model.norm.weight"
    if k == "output.weight":
        return "lm_head.weight"
    if k == "wide_residual_readout.read_logit":
        return "model.language_model.wide_residual_readout.read_logit"
    if k.startswith("vision_encoder."):
        r = k[len("vision_encoder."):]
        pre = "model.vision_tower."
        m = re.match(r"transformer\.layers\.(\d+)\.(.*)", r)
        if m:
            idx, tail = m.group(1), m.group(2)
            if tail.startswith("attention."):
                sub = tail[len("attention."):]
                for a, b in (("wq.", "q_proj."), ("wk.", "k_proj."), ("wv.", "v_proj."), ("wo.", "o_proj.")):
                    if sub.startswith(a):
                        return pre + f"layers.{idx}.attention." + b + sub[len(a):]
            return pre + f"layers.{idx}." + tail
        if r == "patch_conv.weight": return pre + "patch_conv.weight"
        if r == "ln_pre.weight": return pre + "ln_pre.weight"
        return None
    if k == "pre_mm_projector_norm.weight":
        return "model.multi_modal_projector.pre_mm_projector_norm.weight"
    if k == "patch_merger.merging_layer.weight":
        return "model.multi_modal_projector.patch_merger.weight"
    if k == "vision_language_adapter.w_in.weight":
        return "model.multi_modal_projector.w_in.weight"
    if k == "vision_language_adapter.w_out.weight":
        return "model.multi_modal_projector.w_out.weight"
    m = re.match(r"layers\.(\d+)\.(.*)", k)
    if m:
        n, rest = int(m.group(1)), m.group(2)
        rest = rest.replace("writer.discount.retention_logit", "writer.retention_logit")
        for spec in specs:
            b = spec["block"]
            if n == spec["mixer_sub"]:
                if rest.startswith("attention_norm.") or rest.startswith("attention_connection."):
                    return f"model.language_model.layers.{b}." + rest
                if rest.startswith("ffn_norm.") or rest.startswith("ffn_connection."):
                    if spec["ffn_type"] == "moe":
                        return f"model.language_model.layers.{b}." + rest
                if rest.startswith("attention."):
                    sub = rest[len("attention."):]
                    mapped = attn_subkey_map(sub)
                    if mapped is not None:
                        return f"model.language_model.layers.{b}.mixer." + mapped
                    return None
                if spec["ffn_type"] == "moe":
                    mapped = ffn_subkey_map(spec, rest, f"layers.{n}")
                    if mapped is not None:
                        return f"model.language_model.layers.{b}." + mapped
            if spec["ffn_type"] == "dense" and n == spec["ffn_sub"]:
                if rest.startswith("ffn_norm.") or rest.startswith("ffn_connection."):
                    return f"model.language_model.layers.{b}." + rest
                mapped = ffn_subkey_map(spec, rest, f"layers.{n}")
                if mapped is not None:
                    return f"model.language_model.layers.{b}." + mapped
        return None
    # MTP
    if k == "mtp_linear.weight": return "mtp.fc.weight"
    if k == "mtp_norm_h.weight": return "mtp.pre_fc_norm_hidden.weight"
    if k == "mtp_norm_e.weight": return "mtp.pre_fc_norm_embedding.weight"
    if k == "mtp_norm.weight": return "mtp.norm.weight"
    m = re.match(r"mtp_layers\.(\d+)\.(.*)", k)
    if m:
        idx, rest = int(m.group(1)), m.group(2)
        rest = rest.replace("writer.discount.retention_logit", "writer.retention_logit")
        pre = f"mtp.layers.{idx}"
        if rest.startswith("attention_norm.") or rest.startswith("attention_connection."):
            return pre + "." + rest
        if rest.startswith("ffn_norm.") or rest.startswith("ffn_connection."):
            return pre + "." + rest
        if rest.startswith("attention."):
            mapped = attn_subkey_map(rest[len("attention."):])
            if mapped is not None:
                return pre + ".mixer." + mapped
            return None
        mapped = ffn_subkey_map({"ffn_type": "moe"}, rest, f"mtp_layers.{idx}")
        if mapped is not None:
            return pre + "." + mapped
        return None
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir", nargs="?")
    args = ap.parse_args()
    src = Path(args.model_dir)
    out = Path(args.out_dir) if args.out_dir else src
    out.mkdir(parents=True, exist_ok=True)
    params = json.load(open(src/"params.json"))
    specs = parse_pattern(params["hybrid_layer_pattern"])
    # collect native keys first: config flags can depend on which tensors actually exist
    native = []
    idx_path = src/"consolidated.safetensors.index.json"
    if idx_path.exists():
        native = list(json.load(open(idx_path))["weight_map"].keys())
    else:
        import struct, glob
        for f in sorted(glob.glob(str(src/"*.safetensors"))):
            with open(f, "rb") as fh:
                hl = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(hl))
            native += [k for k in hdr if k != "__metadata__"]
    cfg = config_from_params(params, native)
    (out/"config.json").write_text(json.dumps(cfg, indent=2))
    (out/"preprocessor_config.json").write_text(json.dumps({
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "patch_size": params["vision_encoder"]["patch_size"],
        "resample": 3, "rescale_factor": 1.0/255.0,
        "size": {"longest_edge": params["vision_encoder"].get("max_image_size", 1540)}
    }, indent=2))
    aliases = {}
    unmapped = []
    for k in native:
        c = map_key(k, params, specs)
        if c is None:
            unmapped.append(k)
        elif c != k:
            aliases[k] = c
    (out/"tensor_aliases.json").write_text(json.dumps(aliases, indent=0))
    print(f"wrote config/preprocessor/aliases to {out}; aliases={len(aliases)} unmapped={len(unmapped)}")
    for k in unmapped[:40]:
        print("UNMAPPED", k)

if __name__ == "__main__":
    main()
