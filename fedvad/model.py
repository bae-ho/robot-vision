"""Model components of the proposed federated WSVAD method.

Shared, trainable (aggregated by FedNova):  TemporalModule (theta), PromptGenerator (P_G)
Local, trainable (never leaves the client): LowRankPrompt  (Delta P_i = alpha/r * A_i B_i)
Frozen: CLIP visual encoder (features are precomputed), CLIP text encoder, and the
        fixed handcrafted class text features u_c.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Prompt-friendly names for UCF-Crime classes (same order as data.UCF_CLASSES)
UCF_PROMPT_NAMES = ["normal", "abuse", "arrest", "arson", "assault", "burglary", "explosion",
                    "fighting", "road accidents", "robbery", "shooting", "shoplifting",
                    "stealing", "vandalism"]


# ----------------------------------------------------------------------------- text encoders
class CLIPTextEncoder(nn.Module):
    """Frozen CLIP text transformer that accepts learnable context tokens (CoOp style).

    The prompt is "[SOS] X X ... X <class name>. [EOS]"; the X embeddings are replaced
    by the context vectors supplied at call time.
    """

    def __init__(self, class_names, n_ctx, arch="ViT-B/16", device="cpu"):
        super().__init__()
        import clip  # pip install git+https://github.com/openai/CLIP.git
        model, _ = clip.load(arch, device="cpu")
        model = model.float()
        self.transformer = model.transformer
        # (positional embedding set below, truncated)
        self.ln_final = model.ln_final
        self.text_projection = model.text_projection
        self.dtok = model.token_embedding.weight.shape[1]
        self.out_dim = model.text_projection.shape[1]
        self.n_ctx = n_ctx
        prompts = [" ".join(["X"] * n_ctx) + " " + n + "." for n in class_names]
        tok = clip.tokenize(prompts)
        hand = clip.tokenize([f"a video of {n}." for n in class_names])
        with torch.no_grad():
            emb = model.token_embedding(tok)
            self.register_buffer("hand_feats", model.encode_text(hand).float())
        # The text transformer is causal, so tokens after EOT never affect the EOT output.
        # Truncate the 77-token context to the longest prompt (exact, ~5x less memory).
        L = int(tok.argmax(-1).max()) + 1
        self.pos = nn.Parameter(model.positional_embedding[:L].detach().clone())
        for blk in self.transformer.resblocks:
            if blk.attn_mask is not None:
                blk.attn_mask = blk.attn_mask[:L, :L].clone()
        self.register_buffer("prefix", emb[:, :1].clone())
        self.register_buffer("suffix", emb[:, 1 + n_ctx:L].clone())
        self.register_buffer("eot", tok.argmax(-1))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, ctx):
        """ctx: [n_ctx, d] or [B, n_ctx, d] -> text feats [C, D] or [B, C, D]."""
        C = self.prefix.shape[0]
        batched = ctx.dim() == 3
        if not batched:
            ctx = ctx.unsqueeze(0)
        B = ctx.shape[0]
        x = torch.cat([self.prefix.unsqueeze(0).expand(B, -1, -1, -1),
                       ctx.unsqueeze(1).expand(-1, C, -1, -1),
                       self.suffix.unsqueeze(0).expand(B, -1, -1, -1)], dim=2)
        x = x.reshape(B * C, *x.shape[2:]) + self.pos
        x = self.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
        x = self.ln_final(x)
        eot = self.eot.repeat(B)
        x = x[torch.arange(B * C, device=x.device), eot] @ self.text_projection
        x = x.view(B, C, -1)
        return x if batched else x[0]

    def handcrafted(self):
        return self.hand_feats


class SurrogateTextEncoder(nn.Module):
    """Frozen random text encoder with the same interface as CLIPTextEncoder.
    Only for smoke tests when CLIP weights are unavailable."""

    def __init__(self, class_names, n_ctx, dtok=512, out_dim=512, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.dtok, self.out_dim, self.n_ctx = dtok, out_dim, n_ctx
        C = len(class_names)
        self.register_buffer("cls_tok", torch.randn(C, 2, dtok, generator=g) * 0.02)
        self.register_buffer("pos", torch.randn(1, n_ctx + 2, dtok, generator=g) * 0.01)
        self.register_buffer("hand_ctx", torch.randn(n_ctx, dtok, generator=g) * 0.02)
        layer = nn.TransformerEncoderLayer(dtok, 8, dtok * 2, dropout=0.0, batch_first=True)
        self.tf = nn.TransformerEncoder(layer, 2)
        self.proj = nn.Linear(dtok, out_dim, bias=False)
        for p in self.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            self.register_buffer("hand_feats", self.forward(self.hand_ctx))

    def forward(self, ctx):
        C = self.cls_tok.shape[0]
        batched = ctx.dim() == 3
        if not batched:
            ctx = ctx.unsqueeze(0)
        B = ctx.shape[0]
        x = torch.cat([ctx.unsqueeze(1).expand(-1, C, -1, -1),
                       self.cls_tok.unsqueeze(0).expand(B, -1, -1, -1)], 2)
        x = x.reshape(B * C, -1, self.dtok) + self.pos
        x = self.proj(self.tf(x)[:, -1]).view(B, C, -1)
        return x if batched else x[0]

    def handcrafted(self):
        return self.hand_feats


# ----------------------------------------------------------------------------- trainable parts
class TemporalModule(nn.Module):
    """theta: models temporal context over CLIP snippet features; residual so that the
    output stays in CLIP's joint space (needed for cosine similarity with text)."""

    def __init__(self, dim=512, layers=2, heads=8, max_len=256, dropout=0.1):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(dim, dim)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, mask):
        """x [B,T,D], mask [B,T] bool (True = valid)."""
        y = self.tf(x + self.pos[:, :x.shape[1]], src_key_padding_mask=~mask)
        return x + self.out(y)


class PromptGenerator(nn.Module):
    """P_G: shared learnable context, conditioned on the video (temporal output) with a
    small meta-net (CoCoOp-style instance-conditional bias)."""

    def __init__(self, n_ctx, dtok, vis_dim=512, hidden=64):
        super().__init__()
        self.ctx = nn.Parameter(torch.randn(n_ctx, dtok) * 0.02)
        self.meta = nn.Sequential(nn.Linear(vis_dim, hidden), nn.ReLU(inplace=True),
                                  nn.Linear(hidden, dtok))
        nn.init.zeros_(self.meta[-1].weight); nn.init.zeros_(self.meta[-1].bias)

    def forward(self, v=None):
        """v: [B, vis_dim] video descriptor or None -> ctx [n_ctx,d] or [B,n_ctx,d]."""
        if v is None:
            return self.ctx
        return self.ctx.unsqueeze(0) + self.meta(v).unsqueeze(1)


class LowRankPrompt(nn.Module):
    """Delta P_i = (alpha / r) * A_i B_i, kept on the client."""

    def __init__(self, n_ctx, dtok, rank=4, alpha=4.0):
        super().__init__()
        self.A = nn.Parameter(torch.empty(n_ctx, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(rank, dtok))
        self.scale = alpha / rank

    def forward(self):
        return self.scale * self.A @ self.B


# ----------------------------------------------------------------------------- full model
def masked_mean(h, mask):
    m = mask.unsqueeze(-1).float()
    return (h * m).sum(1) / m.sum(1).clamp(min=1)


def cos_logits(h, z, tau):
    """h [B,T,D]; z [C,D] or [B,C,D] -> [B,T,C]."""
    h = F.normalize(h, dim=-1); z = F.normalize(z, dim=-1)
    if z.dim() == 2:
        return h @ z.t() / tau
    return torch.einsum("btd,bcd->btc", h, z) / tau


def anomaly_score(logits, normal_idx=0):
    """s_t = 1 - p_t(Normal)."""
    return 1 - logits.softmax(-1)[..., normal_idx]


def context_separation(h, s, mask):
    """Foreground/background pooling of temporal features weighted by the
    (stop-gradient) anomaly score s_t. Returns f_fg, f_bg [B,D]."""
    s = s.detach() * mask.float()
    b = (1 - s.detach()) * mask.float()
    f_fg = (h * s.unsqueeze(-1)).sum(1) / s.sum(1, keepdim=True).clamp(min=1e-6)
    f_bg = (h * b.unsqueeze(-1)).sum(1) / b.sum(1, keepdim=True).clamp(min=1e-6)
    return f_fg, f_bg


class FedVAD(nn.Module):
    def __init__(self, text_encoder, n_ctx=8, max_len=256, tau=0.07, cond="video",
                 temporal_layers=2):
        super().__init__()
        self.text = text_encoder  # frozen
        self.temporal = TemporalModule(512, layers=temporal_layers, max_len=max_len)
        self.pg = PromptGenerator(n_ctx, text_encoder.dtok)
        self.tau, self.cond = tau, cond

    def shared_state(self):
        """Parameters aggregated by the server (theta and P_G)."""
        return {k: v for k, v in self.state_dict().items()
                if k.startswith("temporal.") or k.startswith("pg.")}

    def shared_parameters(self):
        return [p for n, p in self.named_parameters()
                if n.startswith("temporal.") or n.startswith("pg.")]

    def u(self):
        return self.text.handcrafted()

    def forward(self, x, mask, delta=None, need_global_prompt=False):
        h = self.temporal(x, mask)
        v = masked_mean(h, mask) if self.cond == "video" else None
        ctx_g = self.pg(v)
        out = {"h": h}
        if delta is not None:
            z_i = self.text(ctx_g + delta)
            out["z_i"] = z_i
            if need_global_prompt:
                out["z_g"] = self.text(ctx_g)
            z = z_i
        else:
            z = self.text(ctx_g)
            out["z_g"] = z
        out["logits"] = cos_logits(h, z, self.tau)
        out["s"] = anomaly_score(out["logits"])
        return out
