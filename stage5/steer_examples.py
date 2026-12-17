"""후보 노드를 키운 채 Qwen이 글을 이어 쓰게 해서, 원래 글과 비교한다. (영어)

지정한 층 출력의 모든 토큰에 (세기 × 노드 방향)을 더한다. 노드 방향은 SAE 디코더의 그 노드 행.
세기는 노드 값과 같은 단위다. 4단계에서 노드 값의 크기를 보고 STRENGTHS를 정했다.

실행: python stage5/steer_examples.py
"""
import sys
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage2"))
from sae import TopKSAE

# 4단계에서 뜻이 분명하게 읽힌 노드: 감정적 동요, 자기 부족감, 몸의 피로
NODES = [5089, 15322, 7609]
STRENGTHS = [0, 10, 20, 40]
PROMPTS = ["When I woke up this morning,", "This weekend my friend and I", "Lately I have been",
           "My schedule this week is"]
MAX_NEW_TOKENS = 40


def main():
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load(open(root / "configs/stage2.yaml", encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["name"], dtype=getattr(torch, cfg["model"]["dtype"]), device_map=cfg["model"]["device"])
    model.eval()
    sae = TopKSAE(model.config.hidden_size, cfg["sae"]["n_latents"], cfg["sae"]["k"]).to(model.device)
    sae.load_state_dict(torch.load(root / "outputs/stage2/sae.pt", map_location=model.device)["state_dict"])

    steer = {"vector": None}

    def hook(module, inputs, output):
        if steer["vector"] is None:
            return output
        h = output[0] if isinstance(output, tuple) else output
        h = h + steer["vector"].to(h.dtype)
        return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

    model.model.layers[cfg["layer"] - 1].register_forward_hook(hook)

    lines = []
    for node in NODES:
        lines.append(f"\n=== 노드 {node} ===")
        for prompt in PROMPTS:
            lines.append(f"\n[{prompt}]")
            for strength in STRENGTHS:
                # 노드 값 단위를 원래 hidden state 크기로 바꿔서 더한다
                steer["vector"] = None if strength == 0 else strength * sae.W_dec[node].detach() / sae.input_scale
                enc = tokenizer(prompt, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                         repetition_penalty=1.2)
                text = tokenizer.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True)
                lines.append(f"  세기 {strength:>2}: {' '.join(text.split())}")
    report = "\n".join(lines)
    out_dir = root / "outputs/stage5"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "steer_examples.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
