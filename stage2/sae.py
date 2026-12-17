"""TopK SAE (Gao et al., 2024, "Scaling and evaluating sparse autoencoders").

토큰 하나의 hidden state(2048차원)를 노드 n_latents개의 조합으로 쪼갠다.
토큰마다 값이 가장 큰 노드 k개만 남기고 나머지는 0으로 만든다.

    x ──(인코더)──> 노드 값 (k개만 0보다 큼) ──(디코더)──> x 복원
"""
import torch
import torch.nn as nn


class TopKSAE(nn.Module):
    def __init__(self, d_model, n_latents, k):
        super().__init__()
        self.k = k
        self.b_pre = nn.Parameter(torch.zeros(d_model))
        W_dec = torch.randn(n_latents, d_model)
        W_dec /= W_dec.norm(dim=1, keepdim=True)
        self.W_dec = nn.Parameter(W_dec)              # 행마다 노드 하나의 방향 (길이 1)
        self.W_enc = nn.Parameter(W_dec.T.clone())     # 디코더의 전치로 시작
        self.b_enc = nn.Parameter(torch.zeros(n_latents))
        # 입력 크기를 맞추는 상수. 학습 전에 set_input_scale로 정한다.
        self.register_buffer("input_scale", torch.tensor(1.0))

    def set_input_scale(self, x):
        """평균 길이가 sqrt(d_model)이 되도록 입력에 곱할 상수를 정한다."""
        self.input_scale.fill_(x.shape[1] ** 0.5 / x.norm(dim=1).mean().item())

    def pre_activations(self, x):
        """x: 원래 크기의 hidden state (..., d_model)를 넣는다. 반환: TopK 전 노드 값 (..., n_latents)"""
        return (x * self.input_scale - self.b_pre) @ self.W_enc + self.b_enc

    def encode(self, x):
        """반환: 노드 값 (..., n_latents). 토큰마다 k개만 0보다 크다."""
        pre = self.pre_activations(x)
        values, indices = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, indices, values.relu())

    def decode(self, z):
        """노드 값을 넣는다. 반환: 원래 크기의 hidden state"""
        return (z @ self.W_dec + self.b_pre) / self.input_scale

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z

    @torch.no_grad()
    def normalize_decoder(self):
        self.W_dec /= self.W_dec.norm(dim=1, keepdim=True)
