"""Dreaddit을 받아 data/dreaddit_dataset.json을 만든다.

Dreaddit (Turcan & McKeown, 2019): Reddit 10개 커뮤니티 글에서 잘라 낸 단락(문장 5개 정도).
크라우드 작업자 5명이 "글쓴이가 스트레스를 받고 있나"를 판정해 다수결로 라벨을 붙였다.
스트레스 아님 글도 같은 커뮤니티에서 나왔다.

라벨은 원 데이터 그대로 쓰고, 사람이 다시 읽고 고르지 않는다.
원 데이터의 train/test를 합친 뒤, 같은 글이 두 번 이상 나오면 하나만 남긴다(라벨이 서로 다르면 모두 뺀다).
교차검증은 1단계 이후에서 따로 한다.

실행: python data/build_dreaddit_dataset.py
"""
import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset

OUT_PATH = Path(__file__).parent / "dreaddit_dataset.json"
CONDITION = {1: "stress", 0: "non_stress"}


def main():
    dataset = load_dataset("andreagasparini/dreaddit")
    df = pd.concat([dataset[s].to_pandas().assign(split=s) for s in dataset], ignore_index=True)
    df["text"] = df["text"].str.strip()

    n_labels = df.groupby("text")["label"].transform("nunique")
    conflict = n_labels > 1
    df = df[~conflict].drop_duplicates("text")
    print(f"라벨이 엇갈려 뺀 글 {conflict.sum()}개, 중복 제거 후 {len(df)}개")

    rows = [{"id": f"{r.split}_{r.id}", "text": r.text, "condition": CONDITION[r.label],
             "subreddit": r.subreddit, "confidence": float(r.confidence), "split": r.split}
            for r in df.itertuples()]
    OUT_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(pd.crosstab(df["subreddit"], df["label"].map(CONDITION), margins=True))
    print(f"저장: {OUT_PATH}")


if __name__ == "__main__":
    main()
