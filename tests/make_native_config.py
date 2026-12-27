"""Build a native NemoChonk config.json from a Mistral-format model directory.

Usage: python tests/make_native_config.py <src_model_dir> <out_dir>
"""
import json, os, sys, glob, shutil
from pathlib import Path

if len(sys.argv) != 3:
    sys.exit("usage: make_native_config.py <src_model_dir> <out_dir>")

src = Path(sys.argv[1])
tmp = Path(sys.argv[2])
if not (src / "params.json").is_file():
    sys.exit(f"no params.json in {src}")
if tmp.exists(): shutil.rmtree(tmp)
tmp.mkdir(parents=True)
params = json.load(open(src/"params.json"))
_idx = src/"consolidated.safetensors.index.json"
if _idx.exists():
    native_keys = list(json.load(open(_idx))["weight_map"].keys())
else:
    import struct
    native_keys = []
    for _f in sorted(glob.glob(str(src/"*.safetensors"))):
        with open(_f, "rb") as _fh:
            _hl = struct.unpack("<Q", _fh.read(8))[0]
            native_keys += [k for k in json.loads(_fh.read(_hl)) if k != "__metadata__"]
def conv():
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
        "moe_router_bias_space": "score",
        "moe_shortcut_pos1": params["moe"]["shortcut_moe_pos1"],
        "mtp_num_hidden_layers": params["mtp"]["n_layers"] if params.get("mtp") else 0,
        "mtp_depth": params["mtp"]["depth"],
        "mtp_is_moe": params["mtp"]["is_moe"],
        "mtp_shortcut_moe": params["mtp"].get(
            "shortcut_moe",
            any(k.startswith("mtp_layers.") and "shortcut_moe" in k for k in native_keys),
        ),
        "mtp_dsa_topk": params["mtp"]["dsa"]["topk"],
        "mtp_dsa_n_heads": params["mtp"]["dsa"]["n_heads"],
        "mtp_dsa_head_dim": params["mtp"]["dsa"]["head_dim"],
        "mtp_dsa_norm_eps": params["mtp"]["dsa"]["norm_eps"],
    }
    vc = dict(params["vision_encoder"])
    vc["rms_norm_eps"] = 1e-5
    return {
        "architectures": ["NemoChonkForConditionalGeneration"],
        "model_type": "nemochonk",
        "tie_word_embeddings": False,
        "spatial_merge_size": vc["spatial_merge_size"],
        "image_token_id": vc["image_token_id"],
        "image_break_token_id": vc["image_break_token_id"],
        "image_end_token_id": vc["image_end_token_id"],
        "text_config": tc,
        "vision_config": vc,
    }
json.dump(conv(), open(tmp/"config.json","w"), indent=2)
os.symlink(src/"tekken.json", tmp/"tekken.json")
for f in src.glob("*.safetensors"):
    os.symlink(f, tmp/f.name)
print("wrote", tmp)
