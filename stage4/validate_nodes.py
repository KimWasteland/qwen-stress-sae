"""3단계 후보 노드를 테스트 묶음에서 검증하고, 노드가 무엇에 켜지는지 읽을 거리를 뽑는다. (Dreaddit)

(1) 테스트 묶음 AUC
    묶음마다 그 묶음의 학습 데이터로 뽑힌 노드를 테스트 묶음에 적용한다.
    노드 값(글 토큰 중 최댓값)을 점수로 스트레스 vs 스트레스 아님 AUC를 구하고 5묶음 평균을 낸다.
    p-value는 묶음마다 테스트 글을 복원 추출하는 부트스트랩으로 구한다. 기준은 0.05 / (노드 수 × 과제 수).
(2) 커뮤니티별 AUC
    Dreaddit 스트레스 글은 커뮤니티마다 성격이 다르다(불안, PTSD, 가정폭력, 노숙, 연애 등).
    노드가 특정 커뮤니티에서만 스트레스를 구분하는지 본다. 모든 글이 한 번씩 테스트 묶음에 들어가므로 전체 글로 구한다.
(3) 상위 문서
    SAE 학습에 안 쓴 FineWeb 문서 전체에 노드를 적용해, 값이 가장 큰 문서와 그 토큰 앞뒤를 노드마다 저장한다. 직접 읽고 판정한다.
    Dreaddit 글에서 값이 가장 큰 토큰도 같이 저장한다.

실행: python stage4/validate_nodes.py --config configs/stage4.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stage2"))
from sae import TopKSAE
from train_sae import load_truncated_model, read_texts


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_fold_aucs(values, fold, condition, node, target, contrast):
    """반환: 묶음마다 (테스트 정답, 노드 값) 목록"""
    folds = []
    for f in np.unique(fold):
        test = (fold == f) & np.isin(condition, [target, contrast])
        folds.append(((condition[test] == target).astype(int), values[test, node]))
    return folds


def bootstrap_p_value(folds, stats_cfg):
    """묶음마다 테스트 글을 복원 추출해 5묶음 평균 AUC를 다시 구하고, 0.5 이하가 나온 비율을 p로 쓴다."""
    rng = np.random.default_rng(stats_cfg["seed"])
    not_above = 0
    for _ in range(stats_cfg["n_bootstrap"]):
        aucs = []
        for y, score in folds:
            pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
            idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            aucs.append(roc_auc_score(y[idx], score[idx]))
        not_above += np.mean(aucs) <= 0.5
    return (not_above + 1) / (stats_cfg["n_bootstrap"] + 1)


@torch.no_grad()
def top_tokens(texts, nodes, tokenizer, model, sae, layer, act_cfg, batch):
    """글마다 지정한 노드들의 토큰 최댓값과 그 토큰 위치를 구한다. 반환: (값, 위치, 토큰 id 목록)"""
    block = model.model.layers[layer - 1]
    captured = {}
    hook = block.register_forward_hook(
        lambda module, inputs, output: captured.update(h=output[0] if isinstance(output, tuple) else output))
    values, positions, token_ids = [], [], []
    for i in tqdm(range(0, len(texts), batch), desc="노드 값"):
        enc = tokenizer(texts[i:i + batch], return_tensors="pt", truncation=True,
                        max_length=act_cfg["seq_len"], padding=True).to(model.device)
        model.model(**enc)
        z = sae.encode(captured["h"].float())[..., nodes]  # (글, 토큰, 노드)
        keep = enc.attention_mask.bool()
        if act_cfg["skip_first_token"]:
            keep[:, 0] = False
        best = z.masked_fill(~keep[..., None], 0).max(dim=1)
        values.append(best.values.cpu().numpy())
        positions.append(best.indices.cpu().numpy())
        token_ids += [ids[m].tolist() for ids, m in zip(enc.input_ids, enc.attention_mask.bool())]
    hook.remove()
    return np.concatenate(values), np.concatenate(positions), token_ids


def context(tokenizer, ids, pos, n):
    """가장 크게 켜진 토큰을 [[ ]]로 감싸 앞뒤 n토큰과 함께 보여 준다."""
    left = tokenizer.decode(ids[max(0, pos - n):pos])
    mid = tokenizer.decode(ids[pos:pos + 1])
    right = tokenizer.decode(ids[pos + 1:pos + 1 + n])
    return (left + "[[" + mid + "]]" + right).replace("\n", " ")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage4.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    stage2 = load_config(cfg["paths"]["stage2_config"])
    out_dir = Path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(cfg["paths"]["node_values"])
    values, fold, condition, subreddit = data["values"], data["fold"], data["condition"], data["subreddit"]
    candidates = pd.read_csv(cfg["paths"]["candidates"])
    n_folds_selected = candidates.groupby("노드")["묶음"].nunique()
    nodes = n_folds_selected[n_folds_selected >= cfg["min_folds_selected"]].index.tolist()
    target, contrasts = cfg["tasks"]["target"], cfg["tasks"]["contrasts"]
    alpha = cfg["stats"]["alpha"] / (len(nodes) * len(contrasts))

    # (1) 테스트 묶음 AUC
    rows = []
    for node in nodes:
        row = {"노드": node}
        for contrast in contrasts:
            folds = test_fold_aucs(values, fold, condition, node, target, contrast)
            row[contrast] = np.mean([roc_auc_score(y, s) for y, s in folds])
            row[f"{contrast} p"] = bootstrap_p_value(folds, cfg["stats"])
        row["유의"] = all(row[f"{c} p"] < alpha for c in contrasts)
        row["스트레스 글 중 켜진 비율"] = (values[condition == target, node] > 0).mean()
        row["아닌 글 중 켜진 비율"] = (values[condition != target, node] > 0).mean()
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "test_auc.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    pd.set_option("display.width", 200)
    print(f"유의수준 (Bonferroni): {cfg['stats']['alpha']} / ({len(nodes)} × {len(contrasts)}) = {alpha:.4f}\n")
    print(summary.to_string(index=False, float_format="%.4f"))

    # (2) 커뮤니티별 AUC
    y = (condition == target).astype(int)
    by_sub = []
    for sub in np.unique(subreddit):
        m = subreddit == sub
        row = {"커뮤니티": sub, "스트레스": int(y[m].sum()), "아님": int((1 - y[m]).sum())}
        row.update({f"#{node}": roc_auc_score(y[m], values[m, node]) for node in nodes})
        by_sub.append(row)
    by_sub = pd.DataFrame(by_sub)
    by_sub.to_csv(out_dir / "auc_by_subreddit.csv", index=False, encoding="utf-8-sig", float_format="%.3f")
    print("\n" + by_sub.to_string(index=False, float_format="%.3f"))

    tokenizer, model = load_truncated_model(cfg["model"], stage2["layer"])
    sae = TopKSAE(model.config.hidden_size, stage2["sae"]["n_latents"], stage2["sae"]["k"]).to(model.device)
    sae.load_state_dict(torch.load(cfg["paths"]["sae"], map_location=model.device)["state_dict"])
    top_cfg = cfg["top_docs"]

    # (3) 상위 문서: SAE 학습에 안 쓴 FineWeb 문서, 그리고 Dreaddit 글
    sources = {
        "fineweb": read_texts(stage2["paths"]["corpus_heldout"]),
        "dreaddit": [r["text"] for r in json.loads(Path(stage2["paths"]["dataset"]).read_text(encoding="utf-8"))],
    }
    for name, texts in sources.items():
        doc_values, positions, token_ids = top_tokens(texts, nodes, tokenizer, model, sae, stage2["layer"],
                                                      stage2["activations"], top_cfg["batch"])
        top = []
        for j, node in enumerate(nodes):
            for rank, i in enumerate(np.argsort(-doc_values[:, j])[:top_cfg["n"]], start=1):
                top.append({"노드": node, "순위": rank, "문서": i, "값": doc_values[i, j],
                            **({"라벨": condition[i], "커뮤니티": subreddit[i]} if name == "dreaddit" else {}),
                            "토큰 앞뒤": context(tokenizer, token_ids[i], positions[i, j], top_cfg["context_tokens"])})
        pd.DataFrame(top).to_csv(out_dir / f"top_{name}.csv", index=False, encoding="utf-8-sig", float_format="%.2f")
        print(f"저장: top_{name}.csv (글 {len(texts)}개에 적용)")


if __name__ == "__main__":
    main()
