"""Serving configuration for KIVI (https://arxiv.org/abs/2402.02750)."""

from dataclasses import dataclass


@dataclass
class KIVIConfig:
    enabled: bool = False
    k_bits: int = 2
    v_bits: int = 2
    group_size: int = 32
    residual_length: int = 128

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("KIVI enabled must be a boolean")
        for name in ("k_bits", "v_bits"):
            if type(getattr(self, name)) is not int or getattr(self, name) not in (2, 4):
                raise ValueError(f"KIVI {name} must be 2 or 4")
        if type(self.group_size) is not int or self.group_size not in (32, 64, 128):
            raise ValueError("KIVI group_size must be 32, 64, or 128")
        if (
            type(self.residual_length) is not int
            or self.residual_length < self.group_size
            or self.residual_length % self.group_size
        ):
            raise ValueError("KIVI residual_length must be a positive multiple of group_size")

    @classmethod
    def from_dict(cls, config):
        return cls(**config)

    def validate_model(self, model):
        if model.head_dim % self.group_size:
            raise ValueError("KIVI group_size must divide the model head dimension")
        if model.num_qo_heads % model.num_kv_heads:
            raise ValueError("KIVI requires an integral GQA ratio")

    def cache_bytes(self, model, slots, seq_len, heads, dtype):
        """Exact persistent allocation, including group padding and residual rings."""
        s = (seq_len + self.residual_length - 1) // self.residual_length * self.residual_length
        d, g = model.head_dim, self.group_size
        per_head = (
            s * d * (self.k_bits + self.v_bits) // 8
            + 4 * s * d // g * dtype.itemsize
            + 2 * (self.residual_length + 1) * d * dtype.itemsize
        )
        return model.num_layers * slots * heads * per_head
