from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, List

import torch
from minisgl.distributed import DistributedInfo
from minisgl.utils import cached_load_hf_config

if TYPE_CHECKING:
    from minisgl.models import ModelConfig

from minisgl.attention import ShadowKVConfig
from minisgl.kernel.kvquant import KIVIConfig


@dataclass(frozen=False)
class EngineConfig:
    model_path: str
    tp_info: DistributedInfo
    dtype: torch.dtype
    max_running_req: int = 256
    attention_backend: str = "auto"
    moe_backend: str = "auto"
    cuda_graph_bs: List[int] | None = None
    cuda_graph_max_bs: int | None = None
    page_size: int = 1
    memory_ratio: float = 0.9
    distributed_timeout: float = 60.0
    use_dummy_weight: bool = False
    use_pynccl: bool = True
    max_seq_len_override: int | None = None
    num_page_override: int | None = None  # if not None, will override the number of pages

    additional_config_path: str | None = None
    shadowkv_config: ShadowKVConfig | None = None
    kivi_config: KIVIConfig | None = None

    def __post_init__(self):
        if self.additional_config_path is not None:
            with open(self.additional_config_path, "r") as f:
                additional_config_dict = json.load(f)

            if (
                shadowkv_config_dict := additional_config_dict.get("shadowkv_config", None)
            ) is not None:
                self.shadowkv_config = ShadowKVConfig.from_dict(shadowkv_config_dict)
            if (kivi_dict := additional_config_dict.get("kivi_config")) is not None:
                self.kivi_config = KIVIConfig.from_dict(kivi_dict)

        if self.kivi_config is not None and self.kivi_config.enabled:
            if self.shadowkv_config is not None and self.shadowkv_config.enabled:
                raise ValueError("KIVI and ShadowKV cannot be enabled simultaneously")
            if self.attention_backend not in ("auto", "kivi"):
                raise ValueError("KIVI requires --attention-backend auto or kivi")
            if self.page_size != 1:
                raise ValueError("KIVI currently requires page_size=1")
            if self.dtype not in (torch.float16, torch.bfloat16):
                raise ValueError("KIVI requires float16 or bfloat16 activations")
            self.kivi_config.validate_model(self.model_config)
            self.attention_backend = "kivi"
            if hasattr(self, "cache_type") and self.cache_type != "naive":
                from minisgl.utils import init_logger

                init_logger(__name__).warning(
                    "KIVI uses request-local groups; selecting naive prefix cache"
                )
                self.cache_type = "naive"

    @cached_property
    def hf_config(self):
        return cached_load_hf_config(self.model_path)

    @cached_property
    def model_config(self) -> ModelConfig:
        from minisgl.models import ModelConfig

        return ModelConfig.from_hf(self.hf_config)

    @property
    def max_seq_len(self) -> int:
        if self.max_seq_len_override is not None:
            return self.max_seq_len_override
        return self.model_config.rotary_config.max_position

    @property
    def max_forward_len(self) -> int:
        return self.max_seq_len

    @property
    def distributed_addr(self) -> str:
        return "tcp://127.0.0.1:2333"
