import torch
import torch.nn.functional as F
from model import cos_logits, context_separation, masked_mean


def topk_mil(logits, s, mask, labels, normal_idx=0):
    """Top-k MIL with video-level labels.
    (1) class-level: mean of top-k snippet logits per class -> CE with video class.
    (2) binary: mean of top-k anomaly scores -> BCE with (label != Normal).
    k = max(1, T_valid // 16), as in VadCLIP."""
    B, T, C = logits.shape
    neg = torch.finfo(logits.dtype).min
    lens = mask.sum(1)
    cls_logit, vid_score = [], []
    for b in range(B):
        k = max(1, int(lens[b]) // 16)
        lb = logits[b, :lens[b]]
        cls_logit.append(lb.topk(k, dim=0).values.mean(0))
        vid_score.append(s[b, :lens[b]].topk(k).values.mean())
    cls_logit = torch.stack(cls_logit)
    vid_score = torch.stack(vid_score).clamp(1e-6, 1 - 1e-6)
    y_bin = (labels != normal_idx).float()
    return F.cross_entropy(cls_logit, labels) + F.binary_cross_entropy(vid_score, y_bin)


def pel_loss(h, s, mask, labels, u, tau, normal_idx=0):
    """Context-separation prompt-enhanced loss: the foreground feature must match the
    video's class text, the background feature must match 'Normal'. Text features
    are the fixed u_c (no gradient into text) and s_t is stop-gradient."""
    f_fg, f_bg = context_separation(h, s, mask)
    u = u.detach()
    l_fg = cos_logits(f_fg.unsqueeze(1), u, tau).squeeze(1)
    l_bg = cos_logits(f_bg.unsqueeze(1), u, tau).squeeze(1)
    tgt_bg = torch.full_like(labels, normal_idx)
    return F.cross_entropy(l_fg, labels) + F.cross_entropy(l_bg, tgt_bg)


def grid_scores(h, mask, u, tau):
    """'Common prompt' path (Delta P = 0, fixed u_c): fg/bg class-score grid [B,2,C]."""
    logits = cos_logits(h, u, tau)
    s = 1 - logits.softmax(-1)[..., 0]
    f_fg, f_bg = context_separation(h, s, mask)
    return torch.stack([cos_logits(f_fg.unsqueeze(1), u, tau).squeeze(1),
                        cos_logits(f_bg.unsqueeze(1), u, tau).squeeze(1)], 1)


def distill_loss(g_teacher, g_student, T=2.0):
    """KL(q^T || q^S) over ALL classes (incl. vacant classes absent on this client),
    for both the foreground and background rows."""
    pt = F.softmax(g_teacher / T, -1)
    ls = F.log_softmax(g_student / T, -1)
    return F.kl_div(ls, pt, reduction="batchmean") * T * T / g_teacher.shape[1]


def prompt_loss(z_g, z_i, z_c):
    """Align personalized (z_i) with global (z_G), and global with handcrafted (z_C),
    per class. Keeps Delta P_i a small personalization and P_G anchored to CLIP."""
    if z_g.dim() == 3:  # per-video prompts: average over videos
        z_g, z_i = z_g.mean(0), z_i.mean(0)
    c = lambda a, b: (1 - F.cosine_similarity(a, b, dim=-1)).mean()
    return c(z_i, z_g) + c(z_g, z_c.detach())
