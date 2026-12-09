"""Train and score a learned shot model on shot_model_data.py output, next to the rule engine.

python shot_model_train.py DATA.npz OUT_DIR [--folds 5] [--seeds 3] [--epochs 80] [--device cpu]
                            [--pseudo SHARD_DIR --pseudo-weight 0.3]

Model: a small 1D convolution over each candidate's feature sequence plus its flight summary, with two heads:
shot / not a shot, and made / missed (trained on labelled shots only). The shot head does not see the flight's end
against the labelled CELL boxes (shot_model_data.GLOB_CELL): the rules find shots without any CELL, the app has no
labelled CELLs, and pseudo-labelled rows have none; only the made head uses them, as the rules' --label-cells outcome
does. Evaluation never sees a match it trained on:
the labelled matches are split by event into --folds groups (each fold trains on the others), and the solo practice
videos (match names starting "solo/") are a test set no fold trains on. A candidate is a shot at p >= 0.5 and made at
p >= 0.5; of candidates overlapping in time on the same track (the same flight cut two ways) only the most likely is
kept, and such twins of a labelled shot are not trained on; shots are paired with labels one-to-one within 0.8 s (score_labels.match), the same scoring as the rules.
--pseudo adds the rule engine's confident calls on unlabelled matches (shot_model_data.py --pseudo shards, from events
no labelled match comes from) to every training set, each counting --pseudo-weight of a hand label.
Writes OUT_DIR/report.json (per fold and overall, model and rules) and OUT_DIR/model_fold*.pt.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def build_model(step_f: int, glob_f: int, cell_cols=()):
    import torch.nn as nn
    import torch

    class ShotNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv1d(step_f, 32, 3, padding=1), nn.ReLU(), nn.Conv1d(32, 32, 3, padding=1),
                                      nn.ReLU(), nn.AdaptiveMaxPool1d(1))
            head = lambda: nn.Sequential(nn.Linear(32 + glob_f, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
            self.shot, self.made = head(), head()
            keep = torch.ones(glob_f)
            keep[list(cell_cols)] = 0.0
            self.register_buffer("shot_keep", keep)   # CELL columns set to 0 (the training mean) for the shot head

        def forward(self, seq, g):
            h = self.conv(seq.transpose(1, 2)).squeeze(-1)
            return torch.cat([self.shot(torch.cat([h, g * self.shot_keep], 1)),
                              self.made(torch.cat([h, g], 1))], 1)   # logits: shot, made
    return ShotNet()


def train_one(seq, g, ys, ym, epochs: int, seed: int, device: str, w=None):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    from shot_model_data import GLOB_CELL
    m = build_model(seq.shape[2], g.shape[1], GLOB_CELL).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=2e-3, weight_decay=1e-4)
    S, G = torch.tensor(seq, device=device), torch.tensor(g, device=device)
    Ys, Ym = torch.tensor(ys, dtype=torch.float32, device=device), torch.tensor(ym, dtype=torch.float32, device=device)
    W = torch.tensor(np.ones(len(ys)) if w is None else w, dtype=torch.float32, device=device)
    pos_w = torch.tensor(max(1.0, (len(ys) - ys.sum()) / max(1, ys.sum())), device=device)
    n = len(ys)
    for _ in range(epochs):
        m.train()
        for idx in np.array_split(np.random.permutation(n), max(1, n // 64)):
            i = torch.tensor(idx, device=device)
            out = m(S[i], G[i])
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(out[:, 0], Ys[i], pos_weight=pos_w,
                                                                        reduction="none") * W[i]).mean()
            mk = Ym[i] >= 0
            if mk.any():
                loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(out[mk, 1], Ym[i][mk])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m


def predict(models, seq, g, device):
    import torch
    with torch.no_grad():
        S, G = torch.tensor(seq, device=device), torch.tensor(g, device=device)
        p = np.mean([torch.sigmoid(m.eval()(S, G)).cpu().numpy() for m in models], 0)
    return p[:, 0], p[:, 1]


def pick(idx, ps, pm, meta) -> dict:
    """Shots per match from candidates `idx` with shot probabilities `ps`: p >= 0.5, then, most likely first, a
    candidate overlapping an already kept one on the same track is dropped."""
    by: dict[str, list] = {}
    kept: dict[tuple, list] = {}
    for n in np.argsort(-ps):
        if ps[n] < 0.5:
            break
        m = meta[idx[n]]
        spans = kept.setdefault((m["match"], m.get("track")), [])
        if any(t0 <= m["t_end"] and m["t"] <= t1 for t0, t1 in spans):
            continue
        spans.append((m["t"], m["t_end"]))
        by.setdefault(m["match"], []).append({"t": m["t"], "made": bool(pm[n] >= 0.5)})
    return by


def score(windows, shots_by_match):
    """recall/precision of shots and made, score_labels style, over the given windows."""
    from score_labels import match
    t = dict(lab=0, eng=0, tp=0, lab_made=0, eng_made=0, made_tp=0)
    for w in windows:
        ls = w["labels"]
        es = [s for s in shots_by_match(w) if w["window"][0] <= s["t"] < w["window"][1]]
        m = match(ls, [{"t_start": s["t"]} for s in es])
        t["lab"] += len(ls); t["eng"] += len(es); t["tp"] += len(m)
        t["lab_made"] += sum(s["made"] for s in ls); t["eng_made"] += sum(s["made"] for s in es)
        t["made_tp"] += sum(1 for i, j in m if ls[i]["made"] and es[j]["made"])
    d = lambda a, b: round(a / b, 3) if b else None
    return {**t, "recall": d(t["tp"], t["lab"]), "precision": d(t["tp"], t["eng"]),
            "made_recall": d(t["made_tp"], t["lab_made"]), "made_precision": d(t["made_tp"], t["eng_made"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--pseudo")
    ap.add_argument("--pseudo-weight", type=float, default=0.3)
    a = ap.parse_args()
    import torch
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.data)
    seq, g, ys, ym = z["seq"], z["glob"], z["y_shot"].astype(np.float32), z["y_made"].astype(np.float32)
    meta, rules = json.loads(str(z["meta"])), json.loads(str(z["rules"]))
    match = np.array([m["match"] for m in meta])
    hand_w = np.array([0.0 if m.get("twin") else 1.0 for m in meta])
    event = np.array([m.split("/")[0] for m in match])
    events = sorted(e for e in set(event) if e != "solo")
    fold_of = {e: i % a.folds for i, e in enumerate(events)}
    solo = event == "solo"
    ps_seq, ps_g, ps_y = [], [], []
    for f in sorted(Path(a.pseudo).glob("*.npz")) if a.pseudo else []:
        if f.name.split("__")[0] in events or ".tmp" in f.name:
            continue   # never an event a labelled match comes from
        try:
            zz = np.load(f)
            ok = len(zz["y_shot"]) > 0
        except Exception as exc:   # a damaged shard is left out, not fatal
            print("bad shard", f.name, exc, flush=True)
            continue
        if ok:
            ps_seq.append(zz["seq"]); ps_g.append(zz["glob"]); ps_y.append(zz["y_shot"].astype(np.float32))
    if ps_seq:
        ps_seq, ps_g, ps_y = np.concatenate(ps_seq), np.concatenate(ps_g), np.concatenate(ps_y)
    else:
        ps_seq, ps_g, ps_y = seq[:0], g[:0], ys[:0]
        if a.pseudo:
            sys.exit(f"--pseudo {a.pseudo}: no pseudo-labelled rows loaded")

    def fit(tr, nz, seed):
        """Hand-labelled rows `tr` plus every pseudo row (made unknown, down-weighted)."""
        S = np.concatenate([seq[tr], ps_seq]); G = nz(np.concatenate([g[tr], ps_g]))
        Y = np.concatenate([ys[tr], ps_y]); M = np.concatenate([ym[tr], -np.ones(len(ps_y), np.float32)])
        W = np.concatenate([hand_w[tr], np.full(len(ps_y), a.pseudo_weight)])
        return train_one(S, G, Y, M, a.epochs, seed, a.device, W)

    def norm(train_idx):
        mu, sd = g[train_idx].mean(0), g[train_idx].std(0) + 1e-6
        return lambda x: ((x - mu) / sd).astype(np.float32)

    rule_by = lambda w: w["rules"]
    report = {"data": a.data, "candidates": int(len(ys)), "shots": int(ys.sum()), "folds": [],
              "pseudo": {"dir": a.pseudo, "rows": int(len(ps_y)), "shots": int(ps_y.sum()), "weight": a.pseudo_weight},
              "epochs": a.epochs, "seeds": a.seeds,
              "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    cv_windows, cv_model = [], {}
    for fold in range(a.folds):
        test_ev = [e for e in events if fold_of[e] == fold]
        te = np.flatnonzero(np.isin(event, test_ev))
        tr = np.flatnonzero(~np.isin(event, test_ev) & ~solo)
        nz = norm(tr)
        models = [fit(tr, nz, s) for s in range(a.seeds)]
        ps, pm = predict(models, seq[te], nz(g[te]), a.device)
        wins = [w for w in rules if w["match"].split("/")[0] in test_ev]
        by = pick(te, ps, pm, meta)
        cv_model.update(by)
        cv_windows += wins
        r = {"fold": fold, "events": test_ev, "model": score(wins, lambda w: by.get(w["match"], [])),
             "rules": score(wins, rule_by)}
        report["folds"].append(r)
        torch.save([m.state_dict() for m in models], out / f"model_fold{fold}.pt")
        print(json.dumps({"fold": fold, "model": r["model"], "rules": r["rules"]}), flush=True)
    report["cv"] = {"model": score(cv_windows, lambda w: cv_model.get(w["match"], [])),
                    "rules": score(cv_windows, rule_by)}
    # solo practice videos: trained on every labelled match, never on them
    tr = np.flatnonzero(~solo)
    nz = norm(tr)
    models = [fit(tr, nz, s) for s in range(a.seeds)]
    te = np.flatnonzero(solo)
    ps, pm = predict(models, seq[te], nz(g[te]), a.device)
    by = pick(te, ps, pm, meta)
    report["solo"] = {}
    for name in sorted({w["match"] for w in rules if w["match"].startswith("solo/")}):
        wins = [w for w in rules if w["match"] == name]
        report["solo"][name] = {"model": score(wins, lambda w: by.get(w["match"], [])), "rules": score(wins, rule_by)}
    torch.save({"models": [m.state_dict() for m in models], "glob_mean": g[tr].mean(0).tolist(),
                "glob_std": (g[tr].std(0) + 1e-6).tolist()}, out / "model_all.pt")
    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({"cv": report["cv"], "solo": report["solo"]}, indent=1))


if __name__ == "__main__":
    main()
