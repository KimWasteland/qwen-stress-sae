"""학습 묶음에서 스트레스 글에서만 유독 커지는 SAE 노드를 찾는다. (Dreaddit)

1. 글마다 지정한 층의 hidden state를 SAE에 넣고, 노드마다 모든 토큰 중 최댓값을 그 글의 노드 값으로 쓴다.
2. 라벨과 커뮤니티 비율을 함께 맞춰 글 전체를 5묶음으로 나눈다. 묶음마다 나머지 4묶음(학습 묶음)만 써서
   학습 묶음 스트레스 글 중 절반 이상에서 켜진 노드만 남기고
   남은 노드마다 스트레스 vs 스트레스 아님 AUC를 구해
   높은 순으로 상위 노드를 후보로 둔다. (대조가 하나라 최솟값은 그 AUC 자체)
테스트 묶음은 여기서 쓰지 않는다. 후보 노드를 테스트 묶음에 적용하는 것은 4단계.

실행: python stage3/find_candidate_nodes.py --config configs/stage3.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage2"))
from sae import TopKSAE
from train_sae import load_truncated_model


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@torch.no_grad()
def node_values(texts, tokenizer, model, sae, layer, act_cfg, batch, nodes=None):
    """글마다 노드별 토큰 최댓값을 구한다. 반환: (글 수, 노드 수). nodes를 주면 그 노드만."""
    block = model.model.layers[layer - 1]
    captured = {}
    hook = block.register_forward_hook(
        lambda module, inputs, output: captured.update(h=output[0] if isinstance(output, tuple) else output))
    out = []
    for i in tqdm(range(0, len(texts), batch), desc="노드 값"):
        enc = tokenizer(texts[i:i + batch], return_tensors="pt", truncation=True,
                        max_length=act_cfg["seq_len"], padding=True).to(model.device)
        model.model(**enc)
        z = sae.encode(captured["h"].float())  # (글, 토큰, 노드)
        if nodes is not None:
            z = z[..., nodes]
        keep = enc.attention_mask.bool()
        if act_cfg["skip_first_token"]:
            keep[:, 0] = False  # 오른쪽 패딩이라 0번 위치가 항상 글의 첫 토큰
        out.append(z.masked_fill(~keep[..., None], 0).max(dim=1).values.cpu().numpy())
    hook.remove()
    return np.concatenate(out)


def auc_per_node(values, y):
    """노드마다 AUC를 한꺼번에 구한다 (순위 합 공식). values: (글 수, 노드 수), y: 1 = 스트레스"""
    ranks = rankdata(values, axis=0)  # 같은 값은 평균 순위
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    return (ranks[y == 1].sum(axis=0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage3.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    stage2 = load_config(cfg["paths"]["stage2_config"])
    out_dir = Path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = json.loads(Path(cfg["paths"]["data"]).read_text(encoding="utf-8"))
    condition = np.array([r["condition"] for r in rows])
    subreddit = np.array([r["subreddit"] for r in rows])

    tokenizer, model = load_truncated_model(cfg["model"], stage2["layer"])
    sae = TopKSAE(model.config.hidden_size, stage2["sae"]["n_latents"], stage2["sae"]["k"]).to(model.device)
    sae.load_state_dict(torch.load(cfg["paths"]["sae"], map_location=model.device)["state_dict"])
    values = node_values([r["text"] for r in rows], tokenizer, model, sae, stage2["layer"],
                         stage2["activations"], cfg["batch"])

    # 라벨 × 커뮤니티 비율을 맞춘 5묶음. 4단계에서 같은 묶음을 쓰도록 저장한다.
    fold = np.zeros(len(rows), dtype=int)
    strata = np.char.add(np.char.add(condition, "_"), subreddit)
    splitter = StratifiedKFold(cfg["cv"]["folds"], shuffle=True, random_state=cfg["cv"]["seed"])
    for f, (_, test) in enumerate(splitter.split(strata, strata)):
        fold[test] = f
    np.savez_compressed(out_dir / "node_values.npz", values=values, fold=fold, condition=condition,
                        subreddit=subreddit, id=np.array([r["id"] for r in rows]))

    target, contrasts = cfg["tasks"]["target"], cfg["tasks"]["contrasts"]
    candidates = []
    for f in range(cfg["cv"]["folds"]):
        train = fold != f
        is_stress = train & (condition == target)
        active_frac = (values[is_stress] > 0).mean(axis=0)
        kept = np.where(active_frac >= cfg["nodes"]["min_active_frac"])[0]

        aucs = {}
        for contrast in contrasts:
            pair = train & np.isin(condition, [target, contrast])
            aucs[contrast] = auc_per_node(values[pair][:, kept], (condition[pair] == target).astype(int))
        min_auc = np.min(np.stack(list(aucs.values())), axis=0)

        for rank, i in enumerate(np.argsort(-min_auc)[:cfg["nodes"]["n_candidates"]], start=1):
            candidates.append({"묶음": f, "순위": rank, "노드": int(kept[i]),
                               **{c: aucs[c][i] for c in contrasts}, "최솟값": min_auc[i],
                               "스트레스 글 중 켜진 비율": active_frac[kept[i]]})
        print(f"묶음 {f}: 남은 노드 {len(kept)}개, 1위 노드 {kept[np.argmax(min_auc)]} (AUC {min_auc.max():.3f})")

    candidates = pd.DataFrame(candidates)
    candidates.to_csv(out_dir / "candidates.csv", index=False, encoding="utf-8-sig", float_format="%.4f")

    # 묶음이 바뀌어도 같은 노드가 뽑히는지
    stability = candidates.groupby("노드").agg(뽑힌_묶음_수=("묶음", "nunique"), 평균_순위=("순위", "mean"),
                                              평균_최솟값=("최솟값", "mean")) \
        .sort_values(["뽑힌_묶음_수", "평균_최솟값"], ascending=False)
    stability.to_csv(out_dir / "candidate_stability.csv", encoding="utf-8-sig", float_format="%.4f")
    pd.set_option("display.width", 200)
    print("\n" + stability.to_string(float_format="%.3f"))


if __name__ == "__main__":
    main()
