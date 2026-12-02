"""Federated training of the proposed method with FedNova.

python train.py --train_list ... --test_list ... --gt ... [--text_encoder clip|surrogate]
"""
import argparse, copy, json, os, random, time
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

from data import UCF_CLASSES, read_list, split_by_event, FeatureDataset, load_test
from model import (FedVAD, LowRankPrompt, CLIPTextEncoder, SurrogateTextEncoder,
                   UCF_PROMPT_NAMES)
from losses import topk_mil, pel_loss, grid_scores, distill_loss, prompt_loss


def collate(batch):
    x = torch.stack([b[0] for b in batch])
    lens = torch.tensor([b[1] for b in batch])
    y = torch.tensor([b[2] for b in batch])
    mask = torch.arange(x.shape[1])[None] < lens[:, None]
    return x, mask, y


# ----------------------------------------------------------------------------- FedNova
def fednova_aggregate(global_state, client_states, n_samples, taus, rho):
    """FedNova (Wang et al., 2020) for local SGD with momentum rho.
    a_i = [tau_i - rho(1-rho^tau_i)/(1-rho)] / (1-rho)  (= tau_i when rho=0)
    d_i = (x - x_i) / a_i ;  x <- x - tau_eff * sum_i p_i d_i,  tau_eff = sum_i p_i a_i."""
    p = np.array(n_samples, dtype=np.float64); p /= p.sum()
    if rho > 0:
        a = [(t - rho * (1 - rho ** t) / (1 - rho)) / (1 - rho) for t in taus]
    else:
        a = list(map(float, taus))
    tau_eff = float(sum(pi * ai for pi, ai in zip(p, a)))
    new = {}
    for k, v in global_state.items():
        if not v.is_floating_point():
            new[k] = client_states[0][k].clone(); continue
        d = sum(pi * (v - cs[k]) / ai for pi, cs, ai in zip(p, client_states, a))
        new[k] = v - tau_eff * d
    return new, tau_eff


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, test_feats, test_gts, device, max_len, delta=None):
    model.eval()
    preds = []
    for f, _ in test_feats:
        T = f.shape[0]
        scores = []
        for st in range(0, T, max_len):
            chunk = torch.from_numpy(f[st:st + max_len]).unsqueeze(0).to(device)
            mask = torch.ones(1, chunk.shape[1], dtype=torch.bool, device=device)
            out = model(chunk, mask, delta=delta)
            scores.append(out["s"][0].cpu().numpy())
        preds.append(np.repeat(np.concatenate(scores), 16))
    pred, gt = np.concatenate(preds), np.concatenate(test_gts)
    n = min(len(pred), len(gt))
    return roc_auc_score(gt[:n], pred[:n]), average_precision_score(gt[:n], pred[:n])


# ----------------------------------------------------------------------------- local training
def local_train(model, teacher, delta_mod, loader, args, rnd, device):
    model.train(); teacher.eval()
    params = model.shared_parameters()
    opt_shared = torch.optim.SGD(params, lr=args.lr, momentum=args.momentum,
                                 weight_decay=args.wd)
    opt_local = torch.optim.Adam(delta_mod.parameters(), lr=args.lr_local)
    lam = args.lambda_pel * min(1.0, (rnd + 1) / max(1, args.pel_warmup))
    u = model.u()
    steps, logs = 0, []
    for _ in range(args.local_epochs):
        for x, mask, y in loader:
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            delta = delta_mod()
            out = model(x, mask, delta=delta, need_global_prompt=args.gamma > 0)
            l_mil = topk_mil(out["logits"], out["s"], mask, y)
            l_pel = pel_loss(out["h"], out["s"], mask, y, u, model.tau)
            with torch.no_grad():
                g_t = grid_scores(teacher.temporal(x, mask), mask, u, model.tau)
            g_s = grid_scores(out["h"], mask, u, model.tau)
            l_kd = distill_loss(g_t, g_s, args.kd_temp)
            l_pr = prompt_loss(out["z_g"], out["z_i"], u) if args.gamma > 0 else torch.zeros((), device=device)
            loss = l_mil + lam * l_pel + args.beta_kd * l_kd + args.gamma * l_pr
            opt_shared.zero_grad(); opt_local.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt_shared.step(); opt_local.step()
            steps += 1
            logs.append([loss.item(), l_mil.item(), l_pel.item(), l_kd.item(), l_pr.item()])
    return steps, np.mean(logs, 0)


def build_text_encoder(args, device):
    if args.text_encoder == "clip":
        return CLIPTextEncoder(UCF_PROMPT_NAMES, args.n_ctx, args.clip_arch).to(device)
    return SurrogateTextEncoder(UCF_PROMPT_NAMES, args.n_ctx).to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_list", required=True)
    ap.add_argument("--test_list", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--root_remap", default=None, help="'old_prefix:new_prefix' for list paths")
    ap.add_argument("--text_encoder", default="clip", choices=["clip", "surrogate"])
    ap.add_argument("--clip_arch", default="ViT-B/16")
    ap.add_argument("--num_clients", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--lr_local", type=float, default=1e-3)
    ap.add_argument("--n_ctx", type=int, default=8)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=4.0)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--cond", default="video", choices=["video", "none"])
    ap.add_argument("--lambda_pel", type=float, default=1.0)
    ap.add_argument("--pel_warmup", type=int, default=5, help="rounds to ramp lambda(r)")
    ap.add_argument("--beta_kd", type=float, default=1.0)
    ap.add_argument("--kd_temp", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/exp")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    classes = UCF_CLASSES

    train_rows = read_list(args.train_list, args.root_remap)
    test_rows = read_list(args.test_list, args.root_remap)
    client_rows, client_classes = split_by_event(train_rows, classes, args.num_clients, args.seed)
    loaders = [DataLoader(FeatureDataset(r, classes, args.max_len), batch_size=args.batch_size,
                          shuffle=True, collate_fn=collate, drop_last=False) for r in client_rows]
    for i, (r, cc) in enumerate(zip(client_rows, client_classes)):
        print(f"client {i}: {len(r)} videos, classes {[classes[c] for c in cc]}")
    test_feats, test_gts = load_test(test_rows, classes, args.gt)

    text = build_text_encoder(args, device)
    model = FedVAD(text, args.n_ctx, args.max_len, args.tau, args.cond).to(device)
    deltas = [LowRankPrompt(args.n_ctx, text.dtok, args.rank, args.alpha).to(device)
              for _ in range(args.num_clients)]
    global_state = {k: v.clone() for k, v in model.shared_state().items()}

    auc0, ap0 = evaluate(model, test_feats, test_gts, device, args.max_len)
    print(f"[round 0] global AUC {auc0:.4f} AP {ap0:.4f}")
    history, best = [], {"auc": 0}
    for rnd in range(args.rounds):
        t0 = time.time()
        teacher = copy.deepcopy(model); teacher.load_state_dict(global_state, strict=False)
        states, taus, ns, losses = [], [], [], []
        for i in range(args.num_clients):
            model.load_state_dict(global_state, strict=False)
            steps, lg = local_train(model, teacher, deltas[i], loaders[i], args, rnd, device)
            states.append({k: v.detach().clone() for k, v in model.shared_state().items()})
            taus.append(steps); ns.append(len(client_rows[i])); losses.append(lg)
        global_state, tau_eff = fednova_aggregate(global_state, states, ns, taus, args.momentum)
        model.load_state_dict(global_state, strict=False)
        auc, ap_ = evaluate(model, test_feats, test_gts, device, args.max_len)
        pers = [evaluate(model, test_feats, test_gts, device, args.max_len, deltas[i]().detach())
                for i in range(args.num_clients)]
        p_auc = float(np.mean([p[0] for p in pers])); p_ap = float(np.mean([p[1] for p in pers]))
        lg = np.mean(losses, 0)
        rec = dict(round=rnd + 1, global_auc=auc, global_ap=ap_, pers_auc=p_auc, pers_ap=p_ap,
                   loss=lg[0], mil=lg[1], pel=lg[2], kd=lg[3], prompt=lg[4], tau_eff=tau_eff,
                   taus=taus, sec=time.time() - t0)
        history.append(rec)
        print(f"[round {rnd+1}] loss {lg[0]:.3f} (mil {lg[1]:.3f} pel {lg[2]:.3f} kd {lg[3]:.4f} "
              f"prompt {lg[4]:.4f}) | global AUC {auc:.4f} AP {ap_:.4f} | "
              f"personalized AUC {p_auc:.4f} AP {p_ap:.4f} | taus {taus} {rec['sec']:.1f}s", flush=True)
        if auc > best["auc"]:
            best = dict(auc=auc, ap=ap_, round=rnd + 1)
            torch.save({"shared": global_state,
                        "deltas": [d.state_dict() for d in deltas], "args": vars(args)},
                       os.path.join(args.out, "best.pt"))
    json.dump({"args": vars(args), "history": history, "best": best,
               "round0": {"auc": auc0, "ap": ap0}},
              open(os.path.join(args.out, "history.json"), "w"), indent=1)
    print("best", best)


if __name__ == "__main__":
    main()
