"""모든 글을 Qwen에 한 번씩 통과시켜, 레이어별 hidden state를 두 가지 방법으로 줄여 저장한다.

last: 마지막 토큰의 값
mean: 모든 토큰의 평균

글이 3,526개라 float16으로 저장한다 (float32면 2GB가 넘는다).

실행: python stage1/extract_hidden_states.py --config configs/stage1.yaml
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model(model_cfg):
    tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"])
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"],
        dtype=getattr(torch, model_cfg["dtype"]),
        device_map=model_cfg["device"],
    )
    model.eval()  # 가중치는 고정, 학습하지 않음
    return tokenizer, model


@torch.no_grad()
def pooled_hidden_states(text, tokenizer, model):
    """글 하나를 넣는다. 반환: {"last": (레이어 수 + 1, d_model), "mean": (레이어 수 + 1, d_model)}. 0번은 임베딩 출력."""
    inputs = tokenizer(text, return_tensors="pt").to(model.device)  # 채팅 템플릿 없이 원문 그대로
    hidden = torch.stack(model.model(**inputs, output_hidden_states=True).hidden_states)[:, 0]  # (층, 토큰, d_model)
    return {
        "last": hidden[:, -1].float().cpu().numpy().astype(np.float16),
        "mean": hidden.float().mean(dim=1).cpu().numpy().astype(np.float16),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage1.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    rows = json.loads(Path(cfg["paths"]["data"]).read_text(encoding="utf-8"))
    tokenizer, model = load_model(cfg["model"])

    pooled = [pooled_hidden_states(r["text"], tokenizer, model) for r in tqdm(rows, desc="forward pass")]

    out_path = Path(cfg["paths"]["hidden_states"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        **{pooling: np.stack([p[pooling] for p in pooled]) for pooling in cfg["poolings"]},
        id=np.array([r["id"] for r in rows]),
        condition=np.array([r["condition"] for r in rows]),
        subreddit=np.array([r["subreddit"] for r in rows]),
        text=np.array([r["text"] for r in rows]),
    )
    print(f"saved {len(rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
