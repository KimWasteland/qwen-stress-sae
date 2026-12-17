"""학습한 SAE가 hidden state를 얼마나 잘 복원하는지 본다.

두 데이터에서 따로 잰다.
일반 코퍼스 평가용 문서 (학습에 안 쓴 FineWeb 영어 문서)
Dreaddit 글 3,526개 (SAE가 본 적 없는 Reddit 글에서도 복원이 되는지)

지표
FVU: hidden state 분산 중 SAE가 설명 못 한 비율. 낮을수록 좋다.
다음 토큰 손실 (CE): 원래 모델 / 지정한 층 출력을 SAE 복원값으로 바꿔 끼운 모델 / 그 층 출력을 0으로 만든 모델
손실 회복률: (0으로 만든 CE - SAE CE) / (0으로 만든 CE - 원래 CE). 1이면 SAE가 정보를 다 보존.
한 번도 안 켜진 노드 비율

실행: python stage2/evaluate_sae.py --config configs/stage2.yaml
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from sae import TopKSAE
from train_sae import read_texts


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@torch.no_grad()
def evaluate(texts, tokenizer, model, sae, layer, act_cfg, eval_batch):
    """반환: 지표 dict"""
    block = model.model.layers[layer - 1]
    mode = {"replace": None}  # None: 그대로 / "sae": SAE 복원값 / "zero": 0
    captured = {}

    def hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        captured["h"] = h
        if mode["replace"] is None:
            return output
        new_h = sae.decode(sae.encode(h.float())).to(h.dtype) if mode["replace"] == "sae" else torch.zeros_like(h)
        if act_cfg["skip_first_token"]:
            new_h[:, 0] = h[:, 0]  # SAE가 학습하지 않은 첫 토큰은 원래 값 그대로
        return (new_h,) + tuple(output[1:]) if isinstance(output, tuple) else new_h

    handle = block.register_forward_hook(hook)
    ce = {"original": 0.0, "sae": 0.0, "zero": 0.0}
    sq_err, x_sum, x_sq_sum, n_tokens, n_predicted = 0.0, 0.0, 0.0, 0, 0
    fire_count = torch.zeros(sae.W_dec.shape[0], device=model.device)

    for i in range(0, len(texts), eval_batch):
        enc = tokenizer(texts[i:i + eval_batch], return_tensors="pt", truncation=True,
                        max_length=act_cfg["seq_len"], padding=True).to(model.device)
        keep = enc.attention_mask.bool()
        # 다음 토큰 손실: 첫 토큰 위치의 예측부터 마지막 실제 토큰까지
        labels = enc.input_ids[:, 1:].masked_fill(~keep[:, 1:], -100)
        for name in ce:
            mode["replace"] = None if name == "original" else name
            logits = model(**enc).logits[:, :-1].float()
            ce[name] += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
                                        ignore_index=-100, reduction="sum").item()
            if name == "original":
                if act_cfg["skip_first_token"]:
                    keep[:, 0] = False
                x = captured["h"][keep].float()
                z = sae.encode(x)
                sq_err += (x - sae.decode(z)).pow(2).sum().item()
                x_sum = x_sum + x.sum(dim=0)
                x_sq_sum += x.pow(2).sum().item()
                n_tokens += len(x)
                fire_count += (z > 0).sum(dim=0)
        n_predicted += int((labels != -100).sum())
    handle.remove()

    total_var = x_sq_sum - (x_sum.pow(2).sum() / n_tokens).item()
    ce = {k: v / n_predicted for k, v in ce.items()}
    return {
        "토큰 수": n_tokens,
        "FVU": sq_err / total_var,
        "CE 원래": ce["original"],
        "CE SAE": ce["sae"],
        "CE 0으로": ce["zero"],
        "손실 회복률": (ce["zero"] - ce["sae"]) / (ce["zero"] - ce["original"]),
        "안 켜진 노드 비율": (fire_count == 0).float().mean().item(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage2.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out_dir = Path(cfg["paths"]["results_dir"])

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["name"], dtype=getattr(torch, cfg["model"]["dtype"]), device_map=cfg["model"]["device"])
    model.eval()

    checkpoint = torch.load(out_dir / "sae.pt", map_location=model.device)
    sae = TopKSAE(model.config.hidden_size, cfg["sae"]["n_latents"], cfg["sae"]["k"]).to(model.device)
    sae.load_state_dict(checkpoint["state_dict"])

    dataset = json.loads(Path(cfg["paths"]["dataset"]).read_text(encoding="utf-8"))
    datasets = {
        "일반 코퍼스 평가용": read_texts(cfg["paths"]["corpus_eval"]),
        "Dreaddit 글": [r["text"] for r in dataset],
    }
    rows = []
    for name, texts in datasets.items():
        metrics = evaluate(texts, tokenizer, model, sae, cfg["layer"], cfg["activations"], cfg["eval_batch"])
        rows.append({"데이터": name, "문서 수": len(texts), **metrics})
        print(f"{name} 완료", flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "eval_summary.csv", index=False, encoding="utf-8-sig", float_format="%.4f")
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
