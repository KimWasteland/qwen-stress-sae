"""레이어별 probe를 교차검증으로 평가한다. (Dreaddit: 스트레스 vs 스트레스 아님)

과제마다 글을 5묶음으로 나누고, 돌아가면서 한 묶음을 테스트로 쓴다.
1. 테스트 묶음을 뺀 나머지(학습 데이터)를 다시 4묶음으로 나눠, 요약 방법(last/mean)과 층마다
   분류기의 평균 AUC를 구하고 가장 높은 (요약 방법, 층)을 고른다.
2. 고른 조합으로 학습 데이터 전체에 분류기를 학습해 테스트 묶음에 적용한다.
   같은 요약 방법의 0번층 분류기, TF-IDF 분류기, 커뮤니티(subreddit)만 보는 분류기도 같은 학습 데이터로 학습해 적용한다.
3. 5묶음의 테스트 AUC 평균으로 판정한다. 테스트 묶음은 고르는 데 쓰지 않는다.
p-value는 묶음마다 테스트 글을 복원 추출해 평균 AUC를 다시 구하는 부트스트랩으로 구한다.

실행: python stage1/run_probes.py --config configs/stage1.yaml
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from joblib import Parallel, delayed
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def fit_probe(X, y, probe_cfg):
    probe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=probe_cfg["C"], max_iter=probe_cfg["max_iter"]),
    )
    return probe.fit(X, y)


def fit_tfidf(texts, y, tfidf_cfg, probe_cfg):
    """모델 내부를 보지 않고 글자 조각만으로 분류하는 비교 기준."""
    clf = make_pipeline(
        TfidfVectorizer(analyzer=tfidf_cfg["analyzer"], ngram_range=tuple(tfidf_cfg["ngram_range"])),
        LogisticRegression(max_iter=probe_cfg["max_iter"]),
    )
    return clf.fit(texts, y)


def fit_subreddit(subreddits, y, probe_cfg):
    """글이 어느 커뮤니티에서 왔는지만 보는 비교 기준. 주제로 구분되는 정도."""
    clf = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=probe_cfg["max_iter"]))
    return clf.fit(subreddits.reshape(-1, 1), y)


def layer_fold_auc(X_train, y_train, X_val, y_val, probe_cfg):
    probe = fit_probe(X_train.astype(np.float32), y_train, probe_cfg)
    return roc_auc_score(y_val, probe.decision_function(X_val.astype(np.float32)))


def inner_cv_auc(states, y, n_folds, probe_cfg, seed):
    """학습 데이터 안에서 4묶음 교차검증으로 층마다 평균 AUC를 구한다. 반환: (층 수,)"""
    folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(y, y)
    aucs = np.zeros(states.shape[1])
    for train, val in folds:
        # 글이 많아 층마다 따로 돌린다
        aucs += Parallel(n_jobs=12)(
            delayed(layer_fold_auc)(states[train, layer], y[train], states[val, layer], y[val], probe_cfg)
            for layer in range(states.shape[1]))
    return aucs / n_folds


def bootstrap_p_values(fold_results, stats_cfg):
    """묶음마다 테스트 글을 복원 추출해 5묶음 평균 AUC를 다시 구하고,
    최고층이 각 기준보다 낫지 않은 비율을 p-value로 쓴다. (무작위, 0번층, TF-IDF, 커뮤니티)"""
    rng = np.random.default_rng(stats_cfg["seed"])
    n = stats_cfg["n_bootstrap"]
    not_above = np.zeros(4)
    for _ in range(n):
        diffs = np.zeros(4)
        for f in fold_results:
            y = f["y"]
            pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
            idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            auc_best = roc_auc_score(y[idx], f["best"][idx])
            diffs += [auc_best - 0.5,
                      auc_best - roc_auc_score(y[idx], f["layer0"][idx]),
                      auc_best - roc_auc_score(y[idx], f["tfidf"][idx]),
                      auc_best - roc_auc_score(y[idx], f["subreddit"][idx])]
        not_above += diffs <= 0
    # (횟수 + 1) / (n + 1): 한 번도 안 나와도 p가 0이 되지 않게 하는 보수적 계산
    return (not_above + 1) / (n + 1)


def plot_inner_aucs(curves, out_path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for (task, pooling), aucs in curves.items():
        ax.plot(range(len(aucs)), aucs, marker="o", markersize=2,
                linestyle="-" if pooling == "mean" else "--", label=f"{task} ({pooling})")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("layer (0 = embedding)")
    ax.set_ylabel("inner-CV AUC (averaged over outer folds)")
    ax.set_ylim(0.3, 1.02)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage1.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    data = dict(np.load(cfg["paths"]["hidden_states"]))
    target = cfg["tasks"]["target"]
    contrasts = cfg["tasks"]["contrasts"]
    alpha = cfg["stats"]["alpha"] / len(contrasts)  # 과제 수로 Bonferroni 보정
    seed = cfg["stats"]["seed"]

    curves, summary = {}, []
    for contrast in contrasts:
        task = f"{target} vs {contrast}"
        rows = np.where(np.isin(data["condition"], [target, contrast]))[0]
        y_all = (data["condition"][rows] == target).astype(int)
        texts = data["text"][rows]
        subreddits = data["subreddit"][rows]

        fold_results, chosen = [], []
        sum_curves = {p: np.zeros(data[p].shape[1]) for p in cfg["poolings"]}
        outer = StratifiedKFold(cfg["cv"]["outer_folds"], shuffle=True, random_state=seed)
        for train, test in outer.split(y_all, y_all):
            # 1. 학습 데이터 안에서 (요약 방법, 층) 고르기
            inner = {p: inner_cv_auc(data[p][rows][train], y_all[train],
                                     cfg["cv"]["inner_folds"], cfg["probe"], seed)
                     for p in cfg["poolings"]}
            for p in cfg["poolings"]:
                sum_curves[p] += inner[p]
            pooling, layer = max(((p, int(np.argmax(inner[p]))) for p in cfg["poolings"]),
                                 key=lambda pl: inner[pl[0]][pl[1]])
            chosen.append(f"{pooling}{layer}")

            # 2. 학습 데이터 전체로 학습해 테스트 묶음에 적용
            states = data[pooling][rows]
            score = {l: fit_probe(states[train, l].astype(np.float32), y_all[train], cfg["probe"])
                        .decision_function(states[test, l].astype(np.float32)) for l in (layer, 0)}
            tfidf = fit_tfidf(texts[train], y_all[train], cfg["tfidf"], cfg["probe"]) \
                .decision_function(texts[test])
            subreddit = fit_subreddit(subreddits[train], y_all[train], cfg["probe"])                 .decision_function(subreddits[test].reshape(-1, 1))
            fold_results.append({"y": y_all[test], "best": score[layer], "layer0": score[0],
                                 "tfidf": tfidf, "subreddit": subreddit, "length": np.array([len(t) for t in texts[test]])})

        for p in cfg["poolings"]:
            curves[(task, p)] = sum_curves[p] / cfg["cv"]["outer_folds"]

        # 3. 5묶음 평균으로 판정
        mean_auc = lambda key: np.mean([roc_auc_score(f["y"], f[key]) for f in fold_results])
        length_auc = mean_auc("length")
        p_chance, p_layer0, p_tfidf, p_subreddit = bootstrap_p_values(fold_results, cfg["stats"])
        summary.append({
            "과제": task,
            "묶음별로 고른 층": " ".join(chosen),
            "테스트 AUC": mean_auc("best"),
            "0번층 AUC": mean_auc("layer0"),
            "TF-IDF AUC": mean_auc("tfidf"),
            "커뮤니티만 AUC": mean_auc("subreddit"),
            "길이만 AUC": max(length_auc, 1 - length_auc),
            "무작위 p": p_chance,
            "0번층 p": p_layer0,
            "TF-IDF p": p_tfidf,
            "커뮤니티 p": p_subreddit,
            "무작위보다 유의": p_chance < alpha,
            "0번층보다 유의": p_layer0 < alpha,
            "TF-IDF보다 유의": p_tfidf < alpha,
            "커뮤니티보다 유의": p_subreddit < alpha,
            "글 수 (스트레스/대조)": f"{y_all.sum()}/{len(y_all) - y_all.sum()}",
        })
        print(f"{task} 완료: {' '.join(chosen)}", flush=True)

    out_dir = Path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({f"{t} ({p})": a for (t, p), a in curves.items()}).rename_axis("layer") \
        .to_csv(out_dir / "inner_cv_auc_by_layer.csv", encoding="utf-8-sig", float_format="%.4f")
    plot_inner_aucs(curves, out_dir / "inner_cv_auc_by_layer.png")

    summary = pd.DataFrame(summary)
    summary.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    pd.set_option("display.width", 250)
    print(f"\n유의수준 (Bonferroni): {cfg['stats']['alpha']} / {len(contrasts)} = {alpha:.4f}\n")
    print(summary.to_string(index=False, float_format="%.4f"))
    print(f"\n저장: {out_dir}")


if __name__ == "__main__":
    main()
