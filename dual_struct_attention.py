#!/usr/bin/env python
# coding=utf-8
"""Dual-stream structural attention processor utilities."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Dict, Optional, Tuple

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F


SUPPORTED_STRUCT_INTERACTION_STRATEGIES = {
    "temporal",
    "csa_diag",
    "csa_local",
    "temporal_csa_diag",
    "temporal_csa_local",
}


def _parse_interaction_strategy(strategy: str) -> Tuple[bool, bool, Optional[str]]:
    strategy_norm = str(strategy).strip().lower()
    if strategy_norm not in SUPPORTED_STRUCT_INTERACTION_STRATEGIES:
        supported = ", ".join(sorted(SUPPORTED_STRUCT_INTERACTION_STRATEGIES))
        raise ValueError(f"Unsupported interaction strategy '{strategy}'. Supported: {supported}")

    use_temporal = strategy_norm in {"temporal", "temporal_csa_diag", "temporal_csa_local"}
    if strategy_norm in {"csa_diag", "temporal_csa_diag"}:
        return use_temporal, True, "diag"
    if strategy_norm in {"csa_local", "temporal_csa_local"}:
        return use_temporal, True, "local"
    return use_temporal, False, None


class BottleneckAdapter(nn.Module):
    """Two-layer non-linear adapter (not LoRA linear decomposition)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        bottleneck_dim: int,
        zero_init: bool = True,
        adaptive_bottleneck: bool = False,
        adaptive_min_ratio: float = 0.25,
        adaptive_max_ratio: float = 1.0,
        adaptive_init_ratio: float = 1.0,
        adaptive_sharpness: float = 12.0,
    ):
        super().__init__()
        self.down = nn.Linear(in_dim, bottleneck_dim)
        self.up = nn.Linear(bottleneck_dim, out_dim)
        self.act = nn.GELU()
        self.bottleneck_dim = int(bottleneck_dim)
        self.adaptive_bottleneck = bool(adaptive_bottleneck)

        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        if zero_init:
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)
        else:
            nn.init.xavier_uniform_(self.up.weight)
            nn.init.zeros_(self.up.bias)

        if self.adaptive_bottleneck:
            if not (0.0 < adaptive_min_ratio <= adaptive_max_ratio <= 1.0):
                raise ValueError(
                    "adaptive_min_ratio/adaptive_max_ratio must satisfy 0 < min <= max <= 1, "
                    f"got min={adaptive_min_ratio}, max={adaptive_max_ratio}"
                )
            if not (adaptive_min_ratio <= adaptive_init_ratio <= adaptive_max_ratio):
                raise ValueError(
                    "adaptive_init_ratio must satisfy min <= init <= max, "
                    f"got init={adaptive_init_ratio}, min={adaptive_min_ratio}, max={adaptive_max_ratio}"
                )
            if adaptive_sharpness <= 0.0:
                raise ValueError(f"adaptive_sharpness must be > 0, got {adaptive_sharpness}")

            self.adaptive_min_ratio = float(adaptive_min_ratio)
            self.adaptive_max_ratio = float(adaptive_max_ratio)
            self.adaptive_sharpness = float(adaptive_sharpness)

            if math.isclose(self.adaptive_max_ratio, self.adaptive_min_ratio):
                init_logit = 0.0
            else:
                init_norm = (adaptive_init_ratio - adaptive_min_ratio) / (
                    adaptive_max_ratio - adaptive_min_ratio
                )
                init_norm = min(max(init_norm, 1e-4), 1.0 - 1e-4)
                init_logit = math.log(init_norm / (1.0 - init_norm))

            self.ratio_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))
            self.register_buffer(
                "channel_positions",
                torch.linspace(0.0, 1.0, steps=self.bottleneck_dim, dtype=torch.float32),
                persistent=False,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.down(x))
        if self.adaptive_bottleneck:
            ratio = self.get_effective_ratio().to(device=x.device, dtype=x.dtype)
            channel_positions = self.channel_positions.to(device=x.device, dtype=x.dtype)
            channel_mask = torch.sigmoid((ratio - channel_positions) * self.adaptive_sharpness)
            mask_shape = [1] * (x.ndim - 1) + [self.bottleneck_dim]
            x = x * channel_mask.view(*mask_shape)
        return self.up(x)

    def get_effective_ratio(self) -> torch.Tensor:
        if not self.adaptive_bottleneck:
            return torch.tensor(1.0, device=self.down.weight.device, dtype=self.down.weight.dtype)
        if math.isclose(self.adaptive_max_ratio, self.adaptive_min_ratio):
            return torch.tensor(
                self.adaptive_min_ratio,
                device=self.ratio_logit.device,
                dtype=self.ratio_logit.dtype,
            )
        return self.adaptive_min_ratio + (self.adaptive_max_ratio - self.adaptive_min_ratio) * torch.sigmoid(
            self.ratio_logit
        )


class DualStreamStructAttnProcessor2_0(nn.Module):
    """Dual-stream attention processor with trainable structural deltas and temporal mixing."""

    def __init__(
        self,
        hidden_size: int,
        cross_attention_dim: int | None = None,
        num_frames: int = 2,
        bottleneck_ratio: float = 0.25,
        zero_init: bool = True,
        adaptive_bottleneck: bool = False,
        adaptive_min_ratio: float = 0.125,
        adaptive_max_ratio: float = 0.25,
        adaptive_init_ratio: float = 0.25,
        adaptive_sharpness: float = 12.0,
        interaction_strategy: str = "temporal",
        csa_local_window: int = 9,
        timestep_gate_enabled: bool = False,
        timestep_gate_target: str = "csa",
        timestep_gate_init_bias: float = 0.0,
        timestep_gate_init_slope: float = 0.0,
    ):
        super().__init__()
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("DualStreamStructAttnProcessor2_0 requires PyTorch 2.0+.")
        if num_frames < 2:
            raise ValueError(f"num_frames must be >= 2, got {num_frames}")
        if csa_local_window <= 0:
            raise ValueError(f"csa_local_window must be > 0, got {csa_local_window}")
        if csa_local_window % 2 == 0:
            raise ValueError(f"csa_local_window must be odd, got {csa_local_window}")
        if not adaptive_bottleneck and not (0.0 < bottleneck_ratio <= 1.0):
            raise ValueError(f"bottleneck_ratio must be in (0, 1], got {bottleneck_ratio}")
        if timestep_gate_target not in {"csa", "temporal", "both"}:
            raise ValueError(
                f"timestep_gate_target must be one of ['csa', 'temporal', 'both'], got {timestep_gate_target}"
            )
        if adaptive_bottleneck:
            if not (0.0 < adaptive_min_ratio <= adaptive_max_ratio <= 1.0):
                raise ValueError(
                    "adaptive_min_ratio/adaptive_max_ratio must satisfy 0 < min <= max <= 1, "
                    f"got min={adaptive_min_ratio}, max={adaptive_max_ratio}"
                )
            if not (adaptive_min_ratio <= adaptive_init_ratio <= adaptive_max_ratio):
                raise ValueError(
                    "adaptive_init_ratio must satisfy min <= init <= max, "
                    f"got init={adaptive_init_ratio}, min={adaptive_min_ratio}, max={adaptive_max_ratio}"
                )
            if adaptive_sharpness <= 0.0:
                raise ValueError(f"adaptive_sharpness must be > 0, got {adaptive_sharpness}")

        self.hidden_size = hidden_size
        self.cross_attention_dim = cross_attention_dim
        self.frames = int(num_frames)
        self.bottleneck_ratio = float(bottleneck_ratio)
        self.adaptive_bottleneck = bool(adaptive_bottleneck)
        self.adaptive_min_ratio = float(adaptive_min_ratio)
        self.adaptive_max_ratio = float(adaptive_max_ratio)
        self.adaptive_init_ratio = float(adaptive_init_ratio)
        self.adaptive_sharpness = float(adaptive_sharpness)
        self.interaction_strategy = str(interaction_strategy).strip().lower()
        self.use_temporal, self.use_csa, self.csa_mode = _parse_interaction_strategy(self.interaction_strategy)
        self.csa_local_window = int(csa_local_window)
        self.timestep_gate_enabled = bool(timestep_gate_enabled)
        self.timestep_gate_target = str(timestep_gate_target).strip().lower()
        self.timestep_gate_on_csa = self.timestep_gate_enabled and self.timestep_gate_target in {"csa", "both"}
        self.timestep_gate_on_temporal = (
            self.timestep_gate_enabled and self.timestep_gate_target in {"temporal", "both"}
        )

        kv_in_dim = cross_attention_dim or hidden_size
        if self.adaptive_bottleneck:
            capacity_ratio = self.adaptive_max_ratio
            adapter_min_ratio = self.adaptive_min_ratio / capacity_ratio
            adapter_init_ratio = self.adaptive_init_ratio / capacity_ratio
        else:
            capacity_ratio = self.bottleneck_ratio
            adapter_min_ratio = 1.0
            adapter_init_ratio = 1.0

        bottleneck_dim = max(8, int(hidden_size * capacity_ratio))
        self.bottleneck_dim = bottleneck_dim

        self.delta_q = nn.ModuleList(
            [
                BottleneckAdapter(
                    hidden_size,
                    hidden_size,
                    bottleneck_dim,
                    zero_init=zero_init,
                    adaptive_bottleneck=self.adaptive_bottleneck,
                    adaptive_min_ratio=adapter_min_ratio,
                    adaptive_max_ratio=1.0,
                    adaptive_init_ratio=adapter_init_ratio,
                    adaptive_sharpness=self.adaptive_sharpness,
                )
                for _ in range(self.frames)
            ]
        )
        self.delta_k = nn.ModuleList(
            [
                BottleneckAdapter(
                    kv_in_dim,
                    hidden_size,
                    bottleneck_dim,
                    zero_init=zero_init,
                    adaptive_bottleneck=self.adaptive_bottleneck,
                    adaptive_min_ratio=adapter_min_ratio,
                    adaptive_max_ratio=1.0,
                    adaptive_init_ratio=adapter_init_ratio,
                    adaptive_sharpness=self.adaptive_sharpness,
                )
                for _ in range(self.frames)
            ]
        )
        self.delta_v = nn.ModuleList(
            [
                BottleneckAdapter(
                    kv_in_dim,
                    hidden_size,
                    bottleneck_dim,
                    zero_init=zero_init,
                    adaptive_bottleneck=self.adaptive_bottleneck,
                    adaptive_min_ratio=adapter_min_ratio,
                    adaptive_max_ratio=1.0,
                    adaptive_init_ratio=adapter_init_ratio,
                    adaptive_sharpness=self.adaptive_sharpness,
                )
                for _ in range(self.frames)
            ]
        )
        self.delta_out = nn.ModuleList(
            [
                BottleneckAdapter(
                    hidden_size,
                    hidden_size,
                    bottleneck_dim,
                    zero_init=zero_init,
                    adaptive_bottleneck=self.adaptive_bottleneck,
                    adaptive_min_ratio=adapter_min_ratio,
                    adaptive_max_ratio=1.0,
                    adaptive_init_ratio=adapter_init_ratio,
                    adaptive_sharpness=self.adaptive_sharpness,
                )
                for _ in range(self.frames)
            ]
        )

        self.csa_n = nn.LayerNorm(hidden_size, elementwise_affine=True, eps=1e-6)
        self.csa_q = nn.ModuleList([nn.Linear(hidden_size, bottleneck_dim) for _ in range(self.frames)])
        self.csa_k = nn.ModuleList([nn.Linear(hidden_size, bottleneck_dim) for _ in range(self.frames)])
        self.csa_v = nn.ModuleList([nn.Linear(hidden_size, bottleneck_dim) for _ in range(self.frames)])
        self.csa_o = nn.ModuleList([nn.Linear(bottleneck_dim, hidden_size) for _ in range(self.frames)])

        self.temporal_i = nn.Linear(hidden_size, bottleneck_dim)
        self.temporal_n = nn.LayerNorm(hidden_size, elementwise_affine=True, eps=1e-6)
        self.temporal_q = nn.Linear(bottleneck_dim, bottleneck_dim)
        self.temporal_k = nn.Linear(bottleneck_dim, bottleneck_dim)
        self.temporal_v = nn.Linear(bottleneck_dim, bottleneck_dim)
        self.temporal_o = nn.Linear(bottleneck_dim, hidden_size)

        if self.adaptive_bottleneck:
            if math.isclose(adapter_min_ratio, 1.0):
                init_logit = 0.0
            else:
                init_norm = (adapter_init_ratio - adapter_min_ratio) / (1.0 - adapter_min_ratio)
                init_norm = min(max(init_norm, 1e-4), 1.0 - 1e-4)
                init_logit = math.log(init_norm / (1.0 - init_norm))
            self.temporal_ratio_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))
            self.register_buffer(
                "temporal_channel_positions",
                torch.linspace(0.0, 1.0, steps=self.bottleneck_dim, dtype=torch.float32),
                persistent=False,
            )
            self.temporal_adapter_min_ratio = float(adapter_min_ratio)

        if self.timestep_gate_enabled:
            self.timestep_gate_bias = nn.Parameter(
                torch.full((self.frames, self.frames), float(timestep_gate_init_bias), dtype=torch.float32)
            )
            self.timestep_gate_slope = nn.Parameter(
                torch.full((self.frames, self.frames), float(timestep_gate_init_slope), dtype=torch.float32)
            )
            self.temporal_gate_bias = nn.Parameter(
                torch.full((self.frames,), float(timestep_gate_init_bias), dtype=torch.float32)
            )
            self.temporal_gate_slope = nn.Parameter(
                torch.full((self.frames,), float(timestep_gate_init_slope), dtype=torch.float32)
            )

        self._init_weights(zero_init=zero_init)

    def _init_weights(self, zero_init: bool = True) -> None:
        for layer in list(self.csa_q) + list(self.csa_k) + list(self.csa_v):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        for layer in self.csa_o:
            if zero_init:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
            else:
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

        nn.init.xavier_uniform_(self.temporal_i.weight)
        nn.init.zeros_(self.temporal_i.bias)
        if zero_init:
            nn.init.zeros_(self.temporal_o.weight)
            nn.init.zeros_(self.temporal_o.bias)
        else:
            nn.init.xavier_uniform_(self.temporal_o.weight)
            nn.init.zeros_(self.temporal_o.bias)

        for layer in (self.temporal_q, self.temporal_k, self.temporal_v):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        scale: float = 1.0,
        temb: torch.Tensor | None = None,
        interaction_timestep: torch.Tensor | int | float | None = None,
        interaction_num_train_timesteps: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        record_cross_attn = bool(kwargs.get("record_cross_attn", False) or kwargs.get("record_attn", False))
        record_attn_dtype = str(kwargs.get("record_attn_dtype", "float32")).lower()
        record_attn_token_indices = kwargs.get("record_attn_token_indices", None)
        is_cross_attn = encoder_hidden_states is not None

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        bf, _, inner_dim = hidden_states.shape
        if bf % self.frames != 0:
            raise ValueError(
                f"Hidden-state batch {bf} must be divisible by num_frames={self.frames}."
            )

        hidden_states = einops.rearrange(hidden_states, "(b f) d c -> f b d c", f=self.frames)
        if encoder_hidden_states is not None:
            encoder_hidden_states = einops.rearrange(encoder_hidden_states, "(b f) d c -> f b d c", f=self.frames)

        frame_outputs = []
        for frame_idx in range(self.frames):
            hs = hidden_states[frame_idx]
            ctx = encoder_hidden_states[frame_idx] if encoder_hidden_states is not None else None

            batch_size, sequence_length, _ = hs.shape if ctx is None else ctx.shape
            local_mask = None
            if attention_mask is not None:
                local_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
                local_mask = local_mask.view(batch_size, attn.heads, -1, local_mask.shape[-1])

            if attn.group_norm is not None:
                hs = attn.group_norm(hs.transpose(1, 2)).transpose(1, 2)

            query = attn.to_q(hs) + scale * self.delta_q[frame_idx](hs)

            if ctx is None:
                ctx = hs
            elif attn.norm_cross:
                ctx = attn.norm_encoder_hidden_states(ctx)

            key = attn.to_k(ctx) + scale * self.delta_k[frame_idx](ctx)
            value = attn.to_v(ctx) + scale * self.delta_v[frame_idx](ctx)

            head_dim = inner_dim // attn.heads
            query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

            if record_cross_attn and is_cross_attn:
                # Record cross-attention for visualization/diagnostics.
                # To keep memory manageable, prefer recording only selected token indices.
                scale_factor = 1.0 / math.sqrt(float(head_dim))
                scores = torch.matmul(query, key.transpose(-1, -2)) * scale_factor
                if local_mask is not None:
                    scores = scores + local_mask

                scores_fp32 = scores.float()
                if record_attn_token_indices is not None:
                    if not torch.is_tensor(record_attn_token_indices):
                        token_idx = torch.tensor(record_attn_token_indices, device=scores_fp32.device, dtype=torch.long)
                    else:
                        token_idx = record_attn_token_indices.to(device=scores_fp32.device, dtype=torch.long)
                    # weights_sel = exp(score_sel - logsumexp(scores))
                    denom = torch.logsumexp(scores_fp32, dim=-1, keepdim=True)
                    sel = scores_fp32.index_select(dim=-1, index=token_idx)
                    probs = torch.exp(sel - denom)  # (batch, heads, query, m)
                    probs = probs.mean(dim=1)  # (batch, query, m)
                    attn._last_attn_token_indices = token_idx.detach().cpu().tolist()
                else:
                    probs = torch.softmax(scores_fp32, dim=-1)  # (batch, heads, query, tokens)

                if record_attn_dtype == "float16":
                    probs = probs.half()
                elif record_attn_dtype in {"bf16", "bfloat16"}:
                    probs = probs.bfloat16()
                attn._last_attn_probs = probs.detach()

            attn_hidden = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=local_mask,
                dropout_p=0.0,
                is_causal=False,
            )
            attn_hidden = attn_hidden.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
            attn_hidden = attn_hidden.to(query.dtype)

            attn_hidden = attn.to_out[0](attn_hidden) + scale * self.delta_out[frame_idx](attn_hidden)
            attn_hidden = attn.to_out[1](attn_hidden)
            frame_outputs.append(attn_hidden)

        hidden_states = torch.stack(frame_outputs, dim=0)
        stream_batch = hidden_states.shape[1]
        timestep_per_stream = self._extract_timestep_per_stream(
            interaction_timestep=interaction_timestep,
            interaction_num_train_timesteps=interaction_num_train_timesteps,
            stream_batch=stream_batch,
            device=hidden_states.device,
        )

        if self.use_csa:
            hidden_states = self._apply_csa(
                hidden_states=hidden_states,
                scale=scale,
                timestep_per_stream=timestep_per_stream,
            )

        hidden_states = einops.rearrange(hidden_states, "f b d c -> (b f) d c", f=self.frames)

        if self.use_temporal:
            temporal = self.temporal_n(hidden_states)
            temporal = self.temporal_i(temporal)
            if self.adaptive_bottleneck:
                temporal_mask = self._get_temporal_mask(temporal.dtype, temporal.device)
                temporal = temporal * temporal_mask.view(1, 1, -1)
            d = temporal.shape[1]
            temporal = einops.rearrange(temporal, "(b f) d c -> (b d) f c", f=self.frames)

            tq = self.temporal_q(temporal)
            tk = self.temporal_k(temporal)
            tv = self.temporal_v(temporal)
            temporal = F.scaled_dot_product_attention(
                tq,
                tk,
                tv,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
            )
            temporal = self.temporal_o(temporal)
            temporal = einops.rearrange(temporal, "(b d) f c -> (b f) d c", d=d)

            if self.timestep_gate_on_temporal:
                temporal = self._apply_temporal_timestep_gate(
                    temporal=temporal,
                    timestep_per_stream=timestep_per_stream,
                    stream_batch=stream_batch,
                )

            hidden_states = hidden_states + temporal

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size * self.frames, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor
        return hidden_states

    def _apply_csa(
        self,
        hidden_states: torch.Tensor,
        scale: float,
        timestep_per_stream: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # hidden_states: [frames, batch, seq, hidden]
        csa_input = self.csa_n(hidden_states)
        csa_updates = []

        for frame_idx in range(self.frames):
            source_idx = (frame_idx + 1) % self.frames
            target = csa_input[frame_idx]
            source = csa_input[source_idx]

            q = self.csa_q[frame_idx](target)
            k = self.csa_k[source_idx](source)
            v = self.csa_v[source_idx](source)

            if self.csa_mode == "diag":
                msg = self._csa_diag_message(q=q, k=k, v=v)
            elif self.csa_mode == "local":
                msg = self._csa_local_message(q=q, k=k, v=v, local_window=self.csa_local_window)
            else:
                raise RuntimeError(f"Unsupported csa_mode: {self.csa_mode}")

            msg = self.csa_o[frame_idx](msg)

            if self.timestep_gate_on_csa:
                gate = self._compute_pair_timestep_gate(
                    frame_idx=frame_idx,
                    source_idx=source_idx,
                    stream_batch=hidden_states.shape[1],
                    dtype=msg.dtype,
                    device=msg.device,
                    timestep_per_stream=timestep_per_stream,
                )
                msg = msg * gate

            csa_updates.append(msg)

        csa_updates = torch.stack(csa_updates, dim=0)
        return hidden_states + scale * csa_updates

    def _csa_diag_message(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        scale = 1.0 / math.sqrt(float(q.shape[-1]))
        logits = (q * k).sum(dim=-1, keepdim=True) * scale
        weights = torch.sigmoid(logits)
        return weights * v

    def _csa_local_message(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        local_window: int,
    ) -> torch.Tensor:
        radius = local_window // 2
        k_windows, valid_windows = self._build_local_windows(k, radius)
        v_windows, _ = self._build_local_windows(v, radius)

        scale = 1.0 / math.sqrt(float(q.shape[-1]))
        logits = (q.unsqueeze(2) * k_windows).sum(dim=-1) * scale
        logits = logits.float().masked_fill(~valid_windows, -1e4)
        attn = torch.softmax(logits, dim=-1).to(dtype=q.dtype)
        return (attn.unsqueeze(-1) * v_windows).sum(dim=2)

    def _build_local_windows(self, x: torch.Tensor, radius: int) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, channels = x.shape
        if radius <= 0:
            valid = torch.ones((1, seq_len, 1), device=x.device, dtype=torch.bool)
            return x.unsqueeze(2), valid

        pad = torch.zeros((batch_size, radius, channels), device=x.device, dtype=x.dtype)
        x_padded = torch.cat([pad, x, pad], dim=1)
        windows = x_padded.unfold(dimension=1, size=2 * radius + 1, step=1)
        if windows.shape[2] == channels:
            windows = windows.permute(0, 1, 3, 2).contiguous()
        elif windows.shape[3] != channels:
            raise RuntimeError(
                f"Unexpected unfolded window shape {tuple(windows.shape)} for channels={channels}"
            )

        valid_core = torch.ones((1, seq_len, 1), device=x.device, dtype=torch.bool)
        valid_pad = torch.zeros((1, radius, 1), device=x.device, dtype=torch.bool)
        valid_padded = torch.cat([valid_pad, valid_core, valid_pad], dim=1)
        valid_windows = valid_padded.unfold(dimension=1, size=2 * radius + 1, step=1)
        if valid_windows.shape[2] == 1:
            valid_windows = valid_windows.squeeze(2)
        elif valid_windows.shape[3] == 1:
            valid_windows = valid_windows.squeeze(3)
        else:
            raise RuntimeError(
                f"Unexpected unfolded valid-window shape {tuple(valid_windows.shape)}."
            )
        return windows, valid_windows

    def _extract_timestep_per_stream(
        self,
        interaction_timestep: torch.Tensor | int | float | None,
        interaction_num_train_timesteps: int | None,
        stream_batch: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if interaction_timestep is None:
            return None

        if torch.is_tensor(interaction_timestep):
            raw = interaction_timestep.to(device=device, dtype=torch.float32)
        else:
            raw = torch.tensor(interaction_timestep, device=device, dtype=torch.float32)

        if raw.ndim == 0:
            values = raw.view(1, 1).expand(self.frames, stream_batch)
        else:
            flat = raw.reshape(-1)
            if flat.numel() == stream_batch * self.frames:
                values = flat.view(stream_batch, self.frames).transpose(0, 1).contiguous()
            elif flat.numel() == stream_batch:
                values = flat.view(1, stream_batch).expand(self.frames, stream_batch)
            elif flat.numel() == 1:
                values = flat.view(1, 1).expand(self.frames, stream_batch)
            else:
                mean_value = flat.mean()
                values = mean_value.view(1, 1).expand(self.frames, stream_batch)

        total = int(interaction_num_train_timesteps) if interaction_num_train_timesteps is not None else 1000
        denom = max(float(total - 1), 1.0)
        return (values / denom).clamp_(0.0, 1.0)

    def _compute_pair_timestep_gate(
        self,
        frame_idx: int,
        source_idx: int,
        stream_batch: int,
        dtype: torch.dtype,
        device: torch.device,
        timestep_per_stream: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if not self.timestep_gate_on_csa:
            return torch.ones((stream_batch, 1, 1), device=device, dtype=dtype)

        bias = self.timestep_gate_bias[frame_idx, source_idx]
        slope = self.timestep_gate_slope[frame_idx, source_idx]

        if timestep_per_stream is None:
            logits = bias.expand(stream_batch)
        else:
            t = timestep_per_stream[frame_idx].to(device=device, dtype=bias.dtype)
            logits = slope * (t - 0.5) + bias

        gate = torch.sigmoid(logits).to(device=device, dtype=dtype)
        return gate.view(stream_batch, 1, 1)

    def _apply_temporal_timestep_gate(
        self,
        temporal: torch.Tensor,
        timestep_per_stream: Optional[torch.Tensor],
        stream_batch: int,
    ) -> torch.Tensor:
        temporal = einops.rearrange(temporal, "(b f) d c -> f b d c", f=self.frames)
        gate_values = []
        for frame_idx in range(self.frames):
            bias = self.temporal_gate_bias[frame_idx]
            slope = self.temporal_gate_slope[frame_idx]
            if timestep_per_stream is None:
                logits = bias.expand(stream_batch)
            else:
                t = timestep_per_stream[frame_idx].to(device=bias.device, dtype=bias.dtype)
                logits = slope * (t - 0.5) + bias
            gate = torch.sigmoid(logits).to(device=temporal.device, dtype=temporal.dtype)
            gate_values.append(gate.view(stream_batch, 1, 1))

        gates = torch.stack(gate_values, dim=0)
        temporal = temporal * gates
        return einops.rearrange(temporal, "f b d c -> (b f) d c", f=self.frames)

    def _get_temporal_mask(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        if not self.adaptive_bottleneck:
            return torch.ones((self.bottleneck_dim,), device=device, dtype=dtype)

        if math.isclose(self.temporal_adapter_min_ratio, 1.0):
            ratio = torch.tensor(1.0, device=device, dtype=dtype)
        else:
            ratio = self.temporal_adapter_min_ratio + (1.0 - self.temporal_adapter_min_ratio) * torch.sigmoid(
                self.temporal_ratio_logit
            )
            ratio = ratio.to(device=device, dtype=dtype)

        channel_pos = self.temporal_channel_positions.to(device=device, dtype=dtype)
        return torch.sigmoid((ratio - channel_pos) * self.adaptive_sharpness)


def build_unet_struct_attn_processors(
    unet,
    num_frames: int = 2,
    bottleneck_ratio: float = 0.25,
    zero_init: bool = True,
    adaptive_bottleneck: bool = False,
    adaptive_min_ratio: float = 0.125,
    adaptive_max_ratio: float = 0.25,
    adaptive_init_ratio: float = 0.25,
    adaptive_sharpness: float = 12.0,
    adaptive_init_down_ratio: float | None = None,
    adaptive_init_mid_ratio: float | None = None,
    adaptive_init_up_ratio: float | None = None,
    interaction_strategy: str = "temporal",
    csa_local_window: int = 9,
    timestep_gate_enabled: bool = False,
    timestep_gate_target: str = "csa",
    timestep_gate_init_bias: float = 0.0,
    timestep_gate_init_slope: float = 0.0,
) -> Dict[str, nn.Module]:
    """Create a processor mapping matching UNet attention-processor keys."""
    attn_procs: Dict[str, nn.Module] = OrderedDict()
    for name in unet.attn_processors.keys():
        cross_attention_dim = None if name.endswith("attn1.processor") else unet.config.cross_attention_dim

        if name.startswith("mid_block"):
            hidden_size = unet.config.block_out_channels[-1]
            local_init_ratio = adaptive_init_mid_ratio if adaptive_init_mid_ratio is not None else adaptive_init_ratio
        elif name.startswith("up_blocks"):
            block_id = int(name[len("up_blocks.")])
            hidden_size = list(reversed(unet.config.block_out_channels))[block_id]
            local_init_ratio = adaptive_init_up_ratio if adaptive_init_up_ratio is not None else adaptive_init_ratio
        elif name.startswith("down_blocks"):
            block_id = int(name[len("down_blocks.")])
            hidden_size = unet.config.block_out_channels[block_id]
            local_init_ratio = adaptive_init_down_ratio if adaptive_init_down_ratio is not None else adaptive_init_ratio
        else:
            raise ValueError(f"Unsupported attention processor key: {name}")

        attn_procs[name] = DualStreamStructAttnProcessor2_0(
            hidden_size=hidden_size,
            cross_attention_dim=cross_attention_dim,
            num_frames=num_frames,
            bottleneck_ratio=bottleneck_ratio,
            zero_init=zero_init,
            adaptive_bottleneck=adaptive_bottleneck,
            adaptive_min_ratio=adaptive_min_ratio,
            adaptive_max_ratio=adaptive_max_ratio,
            adaptive_init_ratio=local_init_ratio,
            adaptive_sharpness=adaptive_sharpness,
            interaction_strategy=interaction_strategy,
            csa_local_window=csa_local_window,
            timestep_gate_enabled=timestep_gate_enabled,
            timestep_gate_target=timestep_gate_target,
            timestep_gate_init_bias=timestep_gate_init_bias,
            timestep_gate_init_slope=timestep_gate_init_slope,
        )
    return attn_procs


def count_trainable_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
