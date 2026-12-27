"""Unified Dual-Domain Pure-PyTorch LoRA (bf16, 4-bit NF4, multi-GPU sharded, unlearning)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class UnifiedLoRAController:
    def __init__(self):
        self.mode = "base"        # "base" | "episodic" | "fact" | "code"
        self.active_idx = -1
        self.training_mode = False


class KestrelUnifiedLoRALinear(nn.Module):
    def __init__(
        self,
        base_linear: nn.Module,
        controller: UnifiedLoRAController,
        episodic_rank=8,
        fact_rank=2,
        code_rank=2,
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
        self.ranks = {"episodic": episodic_rank, "fact": fact_rank, "code": code_rank}
        self.scales = {
            "episodic": episodic_alpha / episodic_rank,
            "fact": lobe_alpha / fact_rank,
            "code": lobe_alpha / code_rank,
        }
        self.dropout = dropout

        self.banks = nn.ModuleDict({
            "episodic": nn.ModuleDict({"A": nn.ParameterList(), "B": nn.ParameterList()}),
            "fact": nn.ModuleDict({"A": nn.ParameterList(), "B": nn.ParameterList()}),
            "code": nn.ModuleDict({"A": nn.ParameterList(), "B": nn.ParameterList()}),
        })

    def slot_device(self):
        return self.base.weight.device

    def _new_pair(self, rank):
        dev = self.slot_device()
        return (
            nn.Parameter(torch.randn(rank, self.in_features, device=dev, dtype=torch.float32) * 0.02),
            nn.Parameter(torch.zeros(self.out_features, rank, device=dev, dtype=torch.float32)),
        )

    def add_slot(self, bank_name):
        a, b = self._new_pair(self.ranks[bank_name])
        self.banks[bank_name]["A"].append(a)
        self.banks[bank_name]["B"].append(b)

    def remove_slot(self, bank_name, idx):
        keep_a = [p for i, p in enumerate(self.banks[bank_name]["A"]) if i != idx]
        keep_b = [p for i, p in enumerate(self.banks[bank_name]["B"]) if i != idx]
        self.banks[bank_name]["A"] = nn.ParameterList(keep_a)
        self.banks[bank_name]["B"] = nn.ParameterList(keep_b)

    def reset_slot(self, bank_name, idx):
        with torch.no_grad():
            self.banks[bank_name]["A"][idx].normal_(0.0, 0.02)
            self.banks[bank_name]["B"][idx].zero_()
        self.banks[bank_name]["A"][idx].requires_grad = True
        self.banks[bank_name]["B"][idx].requires_grad = True

    def freeze_slot(self, bank_name, idx):
        self.banks[bank_name]["A"][idx].requires_grad = False
        self.banks[bank_name]["B"][idx].requires_grad = False

    def slot_params(self, bank_name, idx):
        return [self.banks[bank_name]["A"][idx], self.banks[bank_name]["B"][idx]]

    def count_slots(self, bank_name):
        return len(self.banks[bank_name]["A"])

    def clear_bank(self, bank_name):
        self.banks[bank_name]["A"] = nn.ParameterList()
        self.banks[bank_name]["B"] = nn.ParameterList()

    def clear_all(self):
        for k in ("episodic", "fact", "code"):
            self.clear_bank(k)

    def forward(self, x):
        base_out = self.base(x)
        mode = self.controller.mode
        idx = self.controller.active_idx
        if mode == "base" or idx < 0:
            return base_out
        A = self.banks[mode]["A"][idx]
        B = self.banks[mode]["B"][idx]
        h = F.dropout(x.float(), p=self.dropout, training=self.controller.training_mode)
        if h.device != A.device:
            h = h.to(A.device)
        delta = F.linear(F.linear(h, A), B) * self.scales[mode]
        return base_out + delta.to(device=base_out.device, dtype=base_out.dtype)
