"""일반 코퍼스 문서를 Qwen에 넣어 지정한 층의 hidden state를 뽑고, 그 자리에서 바로 SAE를 학습한다.
(5천만 토큰의 hidden state를 디스크에 저장하면 200GB가 넘어서, 모으는 즉시 학습에 쓰고 버린다.)

1. 문서를 forward_batch개씩 Qwen에 넣고, 지정한 층의 출력을 토큰 단위로 버퍼에 모은다.
2. 버퍼가 차면 토큰 순서를 섞어 batch_tokens개씩 SAE를 학습한다.
3. n_tokens만큼 학습할 때까지 반복한다.

손실 = 복원 오차 + aux_coef × 보조 손실
복원 오차: 설명 못 한 분산 비율 (FVU). 0이면 완벽히 복원.
보조 손실: 오래 안 켜진(죽은) 노드들로 남은 오차를 설명하게 해서 죽은 노드를 다시 쓰이게 한다.

실행: python stage2/train_sae.py --config configs/stage2.yaml
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from sae import TopKSAE


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_truncated_model(model_cfg, layer):
    """지정한 층까지만 있는 Qwen을 불러온다. 그 뒤 층은 쓰지 않으므로 메모리를 아낀다."""
    tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"])
    config = AutoConfig.from_pretrained(model_cfg["name"])
    config.num_hidden_layers = layer
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"], config=config,
        dtype=getattr(torch, model_cfg["dtype"]), device_map=model_cfg["device"],
    )
    model.eval()
    return tokenizer, model


def read_texts(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


@torch.no_grad()
def layer_outputs(texts, tokenizer, model, layer, act_cfg):
    """문서 묶음을 넣는다. 반환: 지정한 층 출력 중 실제 토큰만 모은 (토큰 수, d_model).
    1단계 hidden_states[layer]와 같은 값 (layer번째 레이어를 통과한 출력)."""
    captured = {}
    hook = model.model.layers[layer - 1].register_forward_hook(
        lambda module, inputs, output: captured.update(h=output[0] if isinstance(output, tuple) else output))
    enc = tokenizer(texts, return_tensors="pt", truncation=True, max_length=act_cfg["seq_len"],
                    padding=True).to(model.device)
    model.model(**enc)
    hook.remove()

    keep = enc.attention_mask.bool()
    if act_cfg["skip_first_token"]:
        keep[:, 0] = False  # 오른쪽 패딩이라 0번 위치가 항상 문서의 첫 토큰
    return captured["h"][keep]


def fill_buffer(texts, start, tokenizer, model, layer, act_cfg):
    """start번 문서부터 buffer_tokens개가 찰 때까지 hidden state를 모은다. 반환: (버퍼, 다음 문서 번호)"""
    chunks, n = [], 0
    while n < act_cfg["buffer_tokens"]:
        batch = [texts[(start + i) % len(texts)] for i in range(act_cfg["forward_batch"])]
        start += act_cfg["forward_batch"]
        h = layer_outputs(batch, tokenizer, model, layer, act_cfg).cpu()
        chunks.append(h)
        n += len(h)
    return torch.cat(chunks), start


def fvu(x, x_hat):
    """설명 못 한 분산 비율"""
    return (x - x_hat).pow(2).sum() / (x - x.mean(dim=0)).pow(2).sum()


def aux_loss(sae, x, x_hat, pre, dead, aux_k):
    """죽은 노드 중 값이 큰 aux_k개로 남은 오차(x - x_hat)를 복원하게 한다."""
    n_dead = int(dead.sum())
    if n_dead == 0:
        return x.new_zeros(())
    residual = (x - x_hat).detach()
    dead_pre = pre.masked_fill(~dead, float("-inf"))
    values, indices = dead_pre.topk(min(aux_k, n_dead), dim=1)
    z_aux = torch.zeros_like(pre).scatter_(1, indices, values.relu())
    return fvu(residual, z_aux @ sae.W_dec / sae.input_scale)


def plot_log(log, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(log["tokens"] / 1e6, log["fvu"])
    axes[0].set_ylabel("FVU (lower is better)")
    axes[1].plot(log["tokens"] / 1e6, log["dead_frac"])
    axes[1].set_ylabel("dead latent fraction")
    for ax in axes:
        ax.set_xlabel("training tokens (M)")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage2.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    act_cfg, sae_cfg, train_cfg = cfg["activations"], cfg["sae"], cfg["train"]
    torch.manual_seed(train_cfg["seed"])

    tokenizer, model = load_truncated_model(cfg["model"], cfg["layer"])
    texts = read_texts(cfg["paths"]["corpus_train"])

    sae = TopKSAE(model.config.hidden_size, sae_cfg["n_latents"], sae_cfg["k"]).to(model.device)
    optimizer = torch.optim.Adam(sae.parameters(), lr=train_cfg["lr"])
    # 마지막으로 켜진 뒤 지난 토큰 수. dead_after_tokens를 넘으면 죽은 노드.
    tokens_since_fired = torch.zeros(sae_cfg["n_latents"], device=model.device)

    log, n_trained, next_doc, step = [], 0, 0, 0
    start_time = time.time()
    while n_trained < train_cfg["n_tokens"]:
        buffer, next_doc = fill_buffer(texts, next_doc, tokenizer, model, cfg["layer"], act_cfg)
        buffer = buffer[torch.randperm(len(buffer))]
        if step == 0:
            # 첫 버퍼로 입력 크기와 출발점(b_pre)을 정한다
            first = buffer[:100000].to(model.device).float()
            sae.set_input_scale(first)
            with torch.no_grad():
                sae.b_pre.copy_((first * sae.input_scale).mean(dim=0))

        for i in range(0, len(buffer) - train_cfg["batch_tokens"] + 1, train_cfg["batch_tokens"]):
            x = buffer[i:i + train_cfg["batch_tokens"]].to(model.device).float()
            pre = sae.pre_activations(x)
            values, indices = pre.topk(sae.k, dim=1)
            z = torch.zeros_like(pre).scatter_(1, indices, values.relu())
            x_hat = sae.decode(z)

            fired = (z > 0).any(dim=0)
            tokens_since_fired += len(x)
            tokens_since_fired[fired] = 0
            dead = tokens_since_fired > sae_cfg["dead_after_tokens"]

            loss_main = fvu(x, x_hat)
            loss = loss_main + sae_cfg["aux_coef"] * aux_loss(sae, x, x_hat, pre, dead, sae_cfg["aux_k"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sae.normalize_decoder()

            n_trained += len(x)
            step += 1
            if step % train_cfg["log_every"] == 0:
                log.append({"step": step, "tokens": n_trained, "fvu": loss_main.item(),
                            "dead_frac": dead.float().mean().item()})
                print(f"step {step} | {n_trained / 1e6:.1f}M 토큰 | FVU {loss_main.item():.4f} | "
                      f"죽은 노드 {dead.float().mean().item():.3f} | {(time.time() - start_time) / 60:.0f}분",
                      flush=True)
            if n_trained >= train_cfg["n_tokens"]:
                break

    out_dir = Path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": sae.state_dict(), "config": cfg}, out_dir / "sae.pt")
    log = pd.DataFrame(log)
    log.to_csv(out_dir / "train_log.csv", index=False)
    plot_log(log, out_dir / "train_log.png")
    print(f"저장: {out_dir} (문서 {next_doc}개 사용)")


if __name__ == "__main__":
    main()
