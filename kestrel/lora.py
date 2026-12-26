"""Pure-PyTorch Dual-Memory LoRA: Prunable Episodic Buffer + Mitosis-Capable Cortical Lobes."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DualLoRAController:
    def __init__(self):
        self.mode = "base"        # "base" | "episodic" | "lobe" | "naive_avg"
        self.active_idx = -1
        self.training_mode = False


class KestrelDualLoRALinear(nn.Module):
    def __init__(
        self,
        base_linear: nn.Linear,
        controller: DualLoRAController,
        episodic_rank=8,
        lobe_rank=2,
        episodic_alpha=16.0,
        lobe_alpha=8.0,
        dropout=0.05,
    ):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False

        self.controller = controller
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.episodic_rank = episodic_rank
        self.lobe_rank = lobe_rank
        self.ep_scale = episodic_alpha / episodic_rank
        self.lobe_scale = lobe_alpha / lobe_rank
        self.dropout = dropout

        self.ep_A = nn.ParameterList()
        self.ep_B = nn.ParameterList()
        self.lobe_A = nn.ParameterList()
        self.lobe_B = nn.ParameterList()

    def _new_pair(self, rank):
        dev = self.base.weight.device
        return (
            nn.Parameter(torch.randn(rank, self.in_features, device=dev, dtype=torch.float32) * 0.02),
            nn.Parameter(torch.zeros(self.out_features, rank, device=dev, dtype=torch.float32)),
        )

    def add_episodic(self):
        a, b = self._new_pair(self.episodic_rank)
        self.ep_A.append(a)
        self.ep_B.append(b)

    def freeze_episodic(self, idx):
        self.ep_A[idx].requires_grad = False
        self.ep_B[idx].requires_grad = False

    def episodic_params(self, idx):
        return [self.ep_A[idx], self.ep_B[idx]]

    def prune_all_episodic(self):
        self.ep_A, self.ep_B = nn.ParameterList(), nn.ParameterList()

    def add_lobe(self):
        a, b = self._new_pair(self.lobe_rank)
        self.lobe_A.append(a)
        self.lobe_B.append(b)

    def reset_lobe(self, idx):
        with torch.no_grad():
            self.lobe_A[idx].normal_(0.0, 0.02)
            self.lobe_B[idx].zero_()
        self.lobe_A[idx].requires_grad = True
        self.lobe_B[idx].requires_grad = True

    def freeze_lobe(self, idx):
        self.lobe_A[idx].requires_grad = False
        self.lobe_B[idx].requires_grad = False

    def lobe_params(self, idx):
        return [self.lobe_A[idx], self.lobe_B[idx]]

    def clear_all(self):
        self.ep_A, self.ep_B = nn.ParameterList(), nn.ParameterList()
        self.lobe_A, self.lobe_B = nn.ParameterList(), nn.ParameterList()

    def forward(self, x):
        base_out = self.base(x)
        mode = self.controller.mode
        idx = self.controller.active_idx
        if mode == "base":
            return base_out

        h = F.dropout(x.float(), p=self.dropout, training=self.controller.training_mode)
        if mode == "episodic" and idx >= 0:
            delta = F.linear(F.linear(h, self.ep_A[idx]), self.ep_B[idx]) * self.ep_scale
            return base_out + delta.to(base_out.dtype)
        if mode == "lobe" and idx >= 0:
            delta = F.linear(F.linear(h, self.lobe_A[idx]), self.lobe_B[idx]) * self.lobe_scale
            return base_out + delta.to(base_out.dtype)
        if mode == "naive_avg":
            n = len(self.ep_A)
            if n == 0:
                return base_out
            delta = None
            for i in range(n):
                d = F.linear(F.linear(h, self.ep_A[i]), self.ep_B[i]) * (self.ep_scale / n)
                delta = d if delta is None else delta + d
            return base_out + delta.to(base_out.dtype)
        return base_out
