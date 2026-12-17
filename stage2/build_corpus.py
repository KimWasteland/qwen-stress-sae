"""SAE 학습용 일반 코퍼스를 만든다. FineWeb 영어 웹 문서를 받아 앞부분만 저장한다.

FineWeb sample-10BT는 train split 하나뿐이라, 한 스트림에서 차례로 나눈다. 셋은 서로 겹치지 않는다.
학습용: 앞에서부터 n_train_docs개
평가용: 그다음 n_eval_docs개
4단계용: 그다음 n_heldout_docs개 (노드가 크게 켜지는 문서를 찾는 데 쓴다)
Dreaddit 글과 연속 overlap_words단어가 같은 문서는 뺀다. 검증 글을 SAE가 미리 보지 않게 하기 위함.
(글이 3,526개라 글마다 문자열 검색을 하면 너무 느려서, 연속 단어 묶음을 집합으로 만들어 비교한다.)

실행: python stage2/build_corpus.py --config configs/stage2.yaml
"""
import argparse
import json
from pathlib import Path

import yaml
from datasets import load_dataset
from tqdm import tqdm


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def word_ngrams(text, n):
    words = text.lower().split()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def save_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage2.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    corpus_cfg, paths = cfg["corpus"], cfg["paths"]

    dataset = json.loads(Path(paths["dataset"]).read_text(encoding="utf-8"))
    n = corpus_cfg["overlap_words"]
    dataset_ngrams = set().union(*(word_ngrams(r["text"], n) for r in dataset))

    parts = [("train", corpus_cfg["n_train_docs"], paths["corpus_train"]),
             ("eval", corpus_cfg["n_eval_docs"], paths["corpus_eval"]),
             ("heldout", corpus_cfg["n_heldout_docs"], paths["corpus_heldout"])]
    stream = iter(load_dataset(corpus_cfg["dataset"], name=corpus_cfg["subset"], split="train", streaming=True))
    for name, n_docs, path in parts:
        docs, n_skipped = [], 0
        with tqdm(total=n_docs, desc=name) as bar:
            while len(docs) < n_docs:
                row = next(stream)
                if word_ngrams(row["text"], n) & dataset_ngrams:
                    n_skipped += 1
                    continue
                docs.append({"id": row["id"], "text": row["text"][:corpus_cfg["max_chars"]]})
                bar.update(1)
        save_jsonl(docs, path)
        print(f"{name}: {len(docs)}개 저장, Dreaddit 글과 겹쳐서 뺀 문서 {n_skipped}개", flush=True)


if __name__ == "__main__":
    main()
