from typing import override

import torch

from exllamav3.model.config import no_value
from exllamav3.modules.hyperconnections import HyperConnection
from exllamav3.modules.mlp import GatedMLP
from .deepseek_v4 import DeepseekV4Config, DeepseekV4Model, DeepseekV4MTPModel


class NexN3Config(DeepseekV4Config):
    """
    Nex-N3 (nex-agi) is a DeepSeek-V4-lineage MoE checkpoint: same native tensor namespace
    (layers.N.attn.{wq_a,wq_b,wkv,wo_a,wo_b,attn_sink}, layers.N.hc_{attn,ffn}_*, hc_head_*,
    embed/head/norm, layers.N.ffn.*) and the same compressor / sparse indexer / hyper-connection
    modules. What differs from the DeepSeek-V4 class is packaging:

      - The first `first_k_dense_replace` layers carry a plain dense FFN (ffn.w1/w2/w3), not the
        hash-routed MoE the V4 class builds when num_hash_layers > 0
      - The checkpoint's compress_ratios / layer_types carry the sparse schedule (0 = sliding,
        4 = CSA, 128 = HCA); the base class reads them, so nothing is derived here. Layers 0-1 are
        sliding-window, and every even layer from 2 carries the indexer (CSA).
      - The router scores with softmax plus a selection-only correction bias (scoring_func
        "softmax" with topk_method "noaux_tc"), which is routing_softmax_bias, not sqrtsoftplus

    Reference: github.com/sii-nex/Nex-N3-266B-Base, vLLM-Nex-N3 plugin, which subclasses
    DeepseekV4Config/DeepseekV4MoE and sets num_hash_layers = 0, first_k_dense_replace = 3.
    """

    arch_string = "NexN3ForCausalLM"
    default_num_hash_layers = 0

    def __init__(
        self,
        directory: str,
        model_classes: dict | None = None,
        **kwargs,
    ):
        super().__init__(
            directory,
            model_classes or {"text": NexN3Model, "mtp": DeepseekV4MTPModel},
            **kwargs
        )

        p = self.cfg_prefix
        self.intermediate_size = self.read_cfg(int, p + "intermediate_size", no_value)
        self.first_k_dense_replace = self.read_cfg(int, p + "first_k_dense_replace", 3)
        self.num_hash_layers = self.read_cfg(int, p + "num_hash_layers", 0)
        assert self.num_hash_layers == 0, \
            "NexN3: hash-routed layers are not part of this checkpoint"
        assert 0 <= self.first_k_dense_replace < self.num_hidden_layers, \
            "NexN3: first_k_dense_replace out of range"

        # RoPE: the checkpoint nests the per-family settings. The compress family (every CSA/HCA
        # layer) is yarn-scaled; the main family (sliding layers) is unscaled. DSV4Attention takes
        # the compress dict directly because yarn_inv_freq reads the scaling keys at the dict's top
        # level -- on the outer dict it sees no rope_type and silently drops the interpolation ramp.
        rs = self.read_cfg(dict, p + "rope_scaling", None)
        self.rope_scaling_main = None
        if isinstance(rs, dict) and isinstance(rs.get("compress"), dict):
            self.rope_scaling = rs["compress"]
            self.rope_scaling_main = rs.get("main")
            c = self.rope_scaling
            assert c.get("rope_type", c.get("type")) == "yarn", \
                f"NexN3: compress rope_scaling is not yarn ({c.get('rope_type')!r})"
            assert abs(float(c.get("rope_theta", 0.0)) - self.compress_rope_theta) < 1e-6, \
                "NexN3: compress rope_scaling theta disagrees with compress_rope_theta"

        # The base class derives layer_types from compress_ratios; cross-check the checkpoint's
        # explicit list and the dense-layer keys so a disagreement is loud instead of silent.
        declared = self.read_cfg(list, p + "layer_types", None)
        if declared:
            m = {
                "sliding_attention": "sliding",
                "compressed_sparse_attention": "csa",
                "heavily_compressed_attention": "hca",
            }
            assert [m[t] for t in declared[:self.num_hidden_layers]] == self.layer_types, \
                "NexN3: layer_types and compress_ratios disagree"
        assert self.read_cfg(int, p + "n_dense_layers", self.first_k_dense_replace) \
            == self.first_k_dense_replace, "NexN3: n_dense_layers disagrees with first_k_dense_replace"
        assert self.read_cfg(int, p + "dense_inter_dim", self.intermediate_size) \
            == self.intermediate_size, "NexN3: dense_inter_dim disagrees with intermediate_size"

        # The top-k renormalization is baked into the routing path; this checkpoint must request it
        self.assert_cfg(bool, p + "norm_topk_prob", True, True)

        # Hyper-connection form. This checkpoint's sites are the identity form: hc_{attn,ffn}_fn
        # holds the 2H pre/post rows per (hidden, stream) pair, and there is no combine matrix.
        # Reading an 8-row identity table as the comb form's (2 + H) * H rows reads past the
        # tensor and produces degenerate/NaN Sinkhorn mixes.
        self.hc_identity = self.read_cfg(str, p + "hc_residual_mode", "comb") == "identity"

    def assert_cfg(
        self,
        expected_type: type | list[type],
        keys: str | list[str],
        expected_value = no_value,
        optional = False
    ):
        # The checkpoint declares scoring_func "softmax" and topk_method "noaux_tc". The reference
        # routes with a softmax affinity over all experts and the correction bias for selection
        # only (see routing_softmax_bias); the base class's sqrtsoftplus assertion does not apply
        if isinstance(keys, str) and keys.endswith("scoring_func"):
            # The base class asserts sqrtsoftplus here; this lineage scores with a plain softmax,
            # so validate the checkpoint's own value rather than the caller's expectation
            actual = self.read_cfg(str, keys, no_value)
            assert actual == "softmax", \
                f"NexN3: expected scoring_func 'softmax', got {actual!r}"
            return
        super().assert_cfg(expected_type, keys, expected_value, optional)


class NexN3Model(DeepseekV4Model):
    config_class = NexN3Config

    @override
    def router_type(self, is_hash: bool) -> str:
        assert not is_hash, "NexN3: no hash-routed layers"
        return "softmax_bias"

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        # Base checkpoint: no chat template, and the inherited DeepSeek role markers are not tokens
        # in this tokenizer. Pass the prompt through instead of emitting literal markup.
        return prompt

    @override
    def make_hc(self, key: str, tag: str):
        if not self.config.hc_identity:
            return super().make_hc(key, tag)
        config = self.config
        return HyperConnection(
            config = config,
            key = f"{key}.hc_{tag}",
            hc_mult = config.hc_mult,
            hidden_size = config.hidden_size,
            sinkhorn_iters = 0,
            hc_eps = config.hc_eps,
            rms_norm_eps = config.rms_norm_eps,
            comb = False,
        )

    @override
    def make_mlp(self, idx: int, key: str):
        config = self.config
        if idx < config.first_k_dense_replace:
            return GatedMLP(
                config = config,
                key = f"{key}.ffn",
                hidden_size = config.hidden_size,
                intermediate_size = config.intermediate_size,
                key_up = "w3",
                key_gate = "w1",
                key_down = "w2",
                qmap = "block.mlp",
                interm_dtype = torch.half,
                out_dtype = torch.float,
                activation_fn = "silu",
                act_limit = config.swiglu_limit,
                select_hq_bits = 2,
            )
        return super().make_mlp(idx, key)
