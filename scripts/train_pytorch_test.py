"""Regression tests for the PyTorch training mask and routed LIBERO configs."""

import pytest
import torch
from torch import nn

from openpi.models_pytorch import gemma_pytorch as gemma
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.training import config
from scripts.benchmark_checkpoint_router_stats import _count_router_params
from scripts.train_pytorch import configure_trainable_parameters


def test_spectral_router_parameters_update():
    cfg = config.get_config("pi05_libero_spatial_lora_sp_baseline_finetune")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        layer = gemma._make_lora_linear(  # noqa: SLF001
            nn.Linear(16, 12), rank=8, alpha=8, bank_count=1, lora_sp_config=gemma.LoRASPConfig(enabled=True)
        )
        x = torch.randn(3, 5, 16)
    routers = [*layer.router_fc1.parameters(), *layer.router_fc2.parameters()]
    before = [p.detach().clone() for p in routers]
    params = configure_trainable_parameters(layer, cfg)
    assert set(params) == {*routers, layer.lora_u.weight, layer.lora_v.weight}
    assert not any(p.requires_grad for p in layer.base_linear.parameters())
    assert _count_router_params(layer)["lora_sp_router"] == sum(p.numel() for p in routers)

    optimizer = torch.optim.AdamW(params, lr=5e-5, weight_decay=0)
    # The second projection starts at zero, so the first needs multiple updates.
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        gemma.LoRALinear.reset_lora_sp_stats()
        output = layer(x)
        (stats,) = gemma.LoRALinear.pop_lora_sp_stats()
        loss = output.square().mean() + cfg.model.lora_sp_router_loss_weight * stats["router_loss"]
        loss.backward()
        optimizer.step()
    assert all(not torch.equal(p, start) for p, start in zip(routers, before, strict=True))


def _meta_model(cfg):
    pytest.importorskip("transformers.models.siglip.check", reason="PI0Pytorch requires the Transformers patch")
    with torch.device("meta"):
        return PI0Pytorch(cfg.model)


@pytest.mark.parametrize(
    ("suffix", "mode"),
    [
        ("bp_e_be_e_bpe", "bp_e_ebpe"),
        ("p_bp_be_p_bpe", "pbp_be_pbpe"),
        ("p_bp_e_be_bpe", "pbp_ebe_bpe"),
    ],
)
def test_phase_ablation_reaches_expert(suffix, mode):
    cfg = config.get_config(f"pi05_libero_spatial_single_lora_tau_gated_router_ablation_{suffix}_finetune")
    model = _meta_model(cfg)
    modes = {m.route_mode for m in model.modules() if isinstance(m, gemma.PERoutedLoRALinear)}
    assert modes == {mode}


@pytest.mark.parametrize("suite", ["spatial", "object", "goal", "10"])
def test_libero_spectral_parameter_budget(suite):
    sp = config.get_config(f"pi05_libero_{suite}_lora_sp_baseline_finetune")
    phase = config.get_config(f"pi05_libero_{suite}_single_lora_tau_gated_router_finetune")
    sp_count = sum(p.numel() for p in configure_trainable_parameters(_meta_model(sp), sp))
    phase_count = sum(p.numel() for p in configure_trainable_parameters(_meta_model(phase), phase))
    assert sp_count == pytest.approx(phase_count, rel=0.003)


@pytest.mark.parametrize("prefix", ["pi0", "pi05"])
@pytest.mark.parametrize("suite", ["spatial", "object", "goal", "10"])
def test_libero_phase_ranks(prefix, suite):
    cfg = config.get_config(f"{prefix}_libero_{suite}_single_lora_tau_gated_router_finetune")
    model = _meta_model(cfg)
    assert {m.rank for m in model.modules() if isinstance(m, gemma.LoRALinear)} == {48}
    assert {m.rank for m in model.modules() if isinstance(m, gemma.PERoutedLoRALinear)} == {96}
