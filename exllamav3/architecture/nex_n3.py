from typing import override

import torch

from exllamav3.model.config import no_value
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
      - The sparse-attention schedule is not in the config (no compress_ratios): layers 0-1 are
        sliding-window only, layer 2 onward pool (HCA), and the even layers from 2 also carry the
        indexer (CSA)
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

        # Sparse-attention schedule (the checkpoint declares none)
        n = self.num_hidden_layers
        self.layer_types = ["sliding", "sliding"] + [
            "csa" if i % 2 == 0 else "hca" for i in range(2, n)
        ]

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
            return
        super().assert_cfg(expected_type, keys, expected_value, optional)


class NexN3Model(DeepseekV4Model):
    config_class = NexN3Config

    @override
    def router_type(self, is_hash: bool) -> str:
        assert not is_hash, "NexN3: no hash-routed layers"
        return "softmax_bias"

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
