"""
oft_ext.py

Shared code for the final-project extension of OpenVLA-OFT. It adds three things to the
authors' model without re-training it:

  1. 4-bit weight loading (bitsandbytes NF4) to cut GPU memory.
  2. Visual token pruning inside the language model to cut latency.
  3. A language-model forward pass written as a plain loop over the 32 layers, which is what
     makes (2) possible and also skips work the action head never uses (the vocabulary logits).

Nothing in the authors' repository is edited. The functions here replace one method on the
loaded model object at run time.
"""

import math
import os
import sys
import time
import types
from dataclasses import dataclass, field

import numpy as np
import torch

OFT_ROOT = "/opt/openvla-oft"
if OFT_ROOT not in sys.path:
    sys.path.insert(0, OFT_ROOT)

from experiments.robot import openvla_utils as ou  # noqa: E402
from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK  # noqa: E402
from transformers.models.llama.modeling_llama import rotate_half  # noqa: E402

NUM_ACTION_TOKENS = ACTION_DIM * NUM_ACTIONS_CHUNK  # 7 x 8 = 56 empty slots the model fills in


@dataclass
class ExtSettings:
    """All switches of the extension. The defaults reproduce the unmodified baseline."""

    quant: str = "none"  # "none" (bf16), "4bit" (whole model), "4bit-llm" (language model only)
    keep: float = 1.0  # fraction of the third-person camera's 256 tokens to keep
    keep_wrist: float = -1.0  # fraction of the wrist camera's 256 tokens to keep (-1: same as keep)
    prune_layer: int = 2  # tokens are dropped just before this language-model layer
    score: str = "attn"  # how tokens are ranked: "attn", "random" or "grid"
    query: str = "action"  # whose attention ranks the tokens: "action", "text" or "both"
    keep_pos: bool = True  # kept tokens keep their original position numbers
    custom_forward: bool = True  # use the layer loop below instead of the authors' call
    strip_hooks: bool = False  # remove the per-layer device hooks that 4-bit loading attaches (see load_vla)
    profile: bool = False  # record time per stage and attention shares (slower, for analysis only)
    stats: dict = field(default_factory=dict)  # filled in when profile is on

    def wrist_keep(self):
        return self.keep if self.keep_wrist < 0 else self.keep_wrist

    def prunes(self):
        return self.keep < 1.0 or self.wrist_keep() < 1.0


def load_vla(cfg, st: ExtSettings):
    """Load the OpenVLA-OFT model, optionally with 4-bit weights. Mirrors the authors' get_vla()."""
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

    ckpt = cfg.pretrained_checkpoint
    if not ou.model_is_on_hf_hub(ckpt):
        try:
            AutoConfig.register("openvla", ou.OpenVLAConfig)
            AutoImageProcessor.register(ou.OpenVLAConfig, ou.PrismaticImageProcessor)
            AutoProcessor.register(ou.OpenVLAConfig, ou.PrismaticProcessor)
            AutoModelForVision2Seq.register(ou.OpenVLAConfig, ou.OpenVLAForActionPrediction)
        except ValueError:
            pass  # already registered in this process
        ou.update_auto_map(ckpt)
        ou.check_model_logic_mismatch(ckpt)

    kwargs = dict(torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True)
    if st.quant != "none":
        from transformers import BitsAndBytesConfig

        # NF4 stores every weight in 4 bits. The arithmetic itself still runs in bf16, like the baseline.
        # "4bit-llm" leaves the two vision encoders and the projector in bf16.
        skip = ["vision_backbone", "projector"] if st.quant == "4bit-llm" else None
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=skip,
        )
    vla = AutoModelForVision2Seq.from_pretrained(ckpt, **kwargs)
    vla.vision_backbone.set_num_images_in_input(cfg.num_images_in_input)
    vla.eval()
    if st.quant == "none":
        vla = vla.to(ou.DEVICE)
    ou._load_dataset_stats(vla, ckpt)

    if st.quant != "none" and st.strip_hooks:
        # Quantized loading goes through `accelerate`, which wraps every sub-module in a hook that checks
        # and moves its inputs to the right device on every call. The whole model sits on one GPU, so the
        # hooks do nothing useful, but they cost time in each of the model's several hundred layers.
        from accelerate.hooks import remove_hook_from_module

        remove_hook_from_module(vla, recurse=True)

    if st.custom_forward:
        install_forward(vla, st)
    return vla


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _attention_from(layer, h, pos, q_idx):
    """
    Attention that the tokens at q_idx pay to every token, in one language-model layer.
    Recomputed by hand because the fast attention routine does not return its weights.
    Returns a tensor of shape (sequence length,), averaged over the 32 heads and over the queries.
    """
    sa = layer.self_attn
    x = layer.input_layernorm(h)
    bsz, seq, _ = x.shape
    q = sa.q_proj(x[:, q_idx]).view(bsz, -1, sa.num_heads, sa.head_dim).transpose(1, 2)
    k = sa.k_proj(x).view(bsz, seq, sa.num_key_value_heads, sa.head_dim).transpose(1, 2)
    cos, sin = sa.rotary_emb(k, pos)  # rotary position code, shape (1, seq, head_dim)
    cos_q, sin_q = cos[:, q_idx].unsqueeze(1), sin[:, q_idx].unsqueeze(1)
    cos_k, sin_k = cos.unsqueeze(1), sin.unsqueeze(1)
    q = q * cos_q + rotate_half(q) * sin_q
    k = k * cos_k + rotate_half(k) * sin_k
    att = torch.softmax(q.float() @ k.float().transpose(-1, -2) / math.sqrt(sa.head_dim), dim=-1)
    return att.mean(dim=(1, 2))[0]  # (seq,)


def _choose_tokens(scores, n_keep, method, gen):
    """Pick n_keep of the 256 tokens of one camera image. Returns sorted indices (0..255)."""
    n = scores.shape[0]
    if n_keep >= n:
        return torch.arange(n, device=scores.device)
    if method == "attn":
        idx = torch.topk(scores, n_keep).indices
    elif method == "random":
        idx = torch.randperm(n, generator=gen)[:n_keep].to(scores.device)
    elif method == "grid":
        idx = torch.linspace(0, n - 1, n_keep, device=scores.device).round().long().unique()
    else:
        raise ValueError(f"unknown score method {method}")
    return idx.sort().values


def install_forward(vla, st: ExtSettings):
    """Replace the model's action-prediction pass with the loop below."""
    lm = vla.language_model.model  # the Llama-2 backbone without its vocabulary head
    layers, final_norm = lm.layers, lm.norm
    n_per_image = vla.vision_backbone.get_num_patches()  # 256
    gen = torch.Generator().manual_seed(0)

    def forward(self, input_embeddings, all_actions_mask, projected_patch_embeddings, attention_mask, labels,
                NUM_PATCHES, NUM_PROMPT_TOKENS, action_head=None):
        # Same input layout as the authors' code:
        #   [BOS] [256 third-person tokens] [256 wrist tokens] [1 robot-state token] [prompt] [56 empty action slots] [stop]
        input_embeddings = input_embeddings * ~all_actions_mask.unsqueeze(-1)
        h = torch.cat([input_embeddings[:, :1], projected_patch_embeddings, input_embeddings[:, 1:]], dim=1)
        seq = h.shape[1]
        pos = torch.arange(seq, device=h.device).unsqueeze(0)

        n_vis = n_per_image * self.vision_backbone.get_num_images_in_input()
        act_from = NUM_PATCHES + NUM_PROMPT_TOKENS  # the authors read the 56 states starting here
        text_idx = torch.arange(1 + NUM_PATCHES, act_from + 1, device=h.device)
        slot_idx = torch.arange(act_from + 1, act_from + 1 + NUM_ACTION_TOKENS, device=h.device)
        q_idx = {"action": slot_idx, "text": text_idx, "both": torch.cat([text_idx, slot_idx])}[st.query]

        n_dropped = 0
        t0 = time.perf_counter()
        for i, layer in enumerate(layers):
            if i == st.prune_layer and (st.prunes() or st.profile):
                scores = _attention_from(layer, h, pos, q_idx) if (st.score == "attn" or st.profile) else None
                if st.profile and scores is not None:
                    st.stats.setdefault("attn_share", []).append([
                        float(scores[1 : 1 + n_per_image].sum()),  # third-person camera
                        float(scores[1 + n_per_image : 1 + n_vis].sum()),  # wrist camera
                        float(scores[1 + n_vis : 1 + NUM_PATCHES].sum()),  # robot state
                        float(scores[1 + NUM_PATCHES : act_from + 1].sum()),  # prompt
                        float(scores[act_from + 1 :].sum()),  # action slots and stop
                    ])
                    st.stats["last_scores"] = scores[1 : 1 + n_vis].float().cpu().numpy()
                if st.prunes():
                    keep_parts = [torch.zeros(1, dtype=torch.long, device=h.device)]  # BOS
                    for cam, frac in enumerate([st.keep, st.wrist_keep()]):
                        lo = 1 + cam * n_per_image
                        cam_scores = scores[lo : lo + n_per_image] if scores is not None else h.new_zeros(n_per_image)
                        chosen = _choose_tokens(cam_scores, max(1, round(frac * n_per_image)), st.score, gen)
                        keep_parts.append(lo + chosen)
                    keep_parts.append(torch.arange(1 + n_vis, seq, device=h.device))  # everything after the images
                    keep_idx = torch.cat(keep_parts)
                    n_dropped = seq - keep_idx.shape[0]
                    h = h[:, keep_idx]
                    pos = pos[:, keep_idx] if st.keep_pos else torch.arange(h.shape[1], device=h.device).unsqueeze(0)
            h = layer(h, attention_mask=None, position_ids=pos)[0]
        h = final_norm(h)
        if st.profile:
            _sync()
            st.stats.setdefault("llm_s", []).append(time.perf_counter() - t0)
            st.stats["tokens_in"] = seq
            st.stats["tokens_after_prune"] = seq - n_dropped

        a0 = act_from - n_dropped
        actions_hidden_states = h[:, a0 : a0 + NUM_ACTION_TOKENS, :]
        normalized = action_head.predict_action(actions_hidden_states)
        normalized = normalized.reshape(NUM_ACTIONS_CHUNK, ACTION_DIM).float().cpu().detach().numpy()
        return normalized, actions_hidden_states

    vla._regression_or_discrete_prediction = types.MethodType(forward, vla)

    if st.profile:
        orig_vision = vla._process_vision_features

        def timed_vision(*args, **kwargs):
            _sync()
            t0 = time.perf_counter()
            out = orig_vision(*args, **kwargs)
            _sync()
            st.stats.setdefault("vision_s", []).append(time.perf_counter() - t0)
            return out

        vla._process_vision_features = timed_vision


def count_layers(vla):
    """How many linear layers are stored in 4 bits, and how many are not."""
    n4 = n16 = 0
    for m in vla.modules():
        name = type(m).__name__
        if name == "Linear4bit":
            n4 += 1
        elif isinstance(m, torch.nn.Linear):
            n16 += 1
    return {"linear_4bit": n4, "linear_bf16": n16}


def gpu_mem_gib():
    return {
        "allocated_gib": round(torch.cuda.memory_allocated() / 2**30, 3),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
    }


def settings_from_args(args) -> ExtSettings:
    return ExtSettings(
        quant=args.quant, keep=args.keep, keep_wrist=args.keep_wrist, prune_layer=args.prune_layer,
        score=args.score, query=args.query, keep_pos=bool(args.keep_pos), custom_forward=bool(args.custom_forward),
        strip_hooks=bool(args.strip_hooks),
    )


def add_setting_args(p):
    p.add_argument("--quant", default="none", choices=["none", "4bit", "4bit-llm"])
    p.add_argument("--keep", type=float, default=1.0)
    p.add_argument("--keep_wrist", type=float, default=-1.0)
    p.add_argument("--prune_layer", type=int, default=2)
    p.add_argument("--score", default="attn", choices=["attn", "random", "grid"])
    p.add_argument("--query", default="action", choices=["action", "text", "both"])
    p.add_argument("--keep_pos", type=int, default=1)
    p.add_argument("--custom_forward", type=int, default=1)
    p.add_argument("--strip_hooks", type=int, default=0)
