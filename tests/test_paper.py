from types import SimpleNamespace as NS
import torch
from torch import nn
from omegaconf import OmegaConf
import pytest

from custom import get_parser
from lvdm.models.ddpm3d import CustomDiffusion
from lvdm.models.ddpm3d_lora import LoRaCrossAttenDiffusion
from lvdm.models.lora import inject_trainable_lora, LoraInjectedLinear
from lvdm.modules.networks.openaimodel3d import UNetModel
from lvdm.modules.encoders.custom_condition import FrozenOpenCLIPEmbedderWrapper
from lvdm.models.samplers.ddim import DDIMSampler
from pipeline.evaluation.timestep_inference_lora import (
    inference_prompt, load_model_checkpoint, get_parser as inference_parser,
)


def test_config():
    cfg = OmegaConf.load("configs/train_customcrafter.yaml")
    assert cfg.model.base_learning_rate == 3e-5
    assert cfg.model.params.loss_type == "l2"
    assert cfg.model.params.prior_loss_weight == 1
    assert cfg.lightning.trainer.max_steps == 10000
    assert not get_parser().parse_args([]).scale_lr
    opts = inference_parser().parse_args([])
    assert (opts.height, opts.width, opts.ddim_steps, opts.unconditional_guidance_scale) == (320, 512, 50, 12)
    assert (opts.mid_step, opts.begin_scale, opts.mid_scale) == (5, .4, .8)


@pytest.mark.parametrize("mode", ["train", "inference"])
def test_spatial_only(mode):
    cfg = OmegaConf.load(f"configs/{mode}_customcrafter.yaml").model.params
    with torch.device("meta"):
        model = UNetModel(**cfg.unet_config.params)
        model.requires_grad_(False)
        inject_trainable_lora(model, cfg.inject_unet_key_word, r=cfg.lora_rank,
                              module_child_name=cfg.inject_unet_child_name,
                              inject_init_attn=False, inject_ta=False)
    modules = dict(model.named_modules())
    found = {name for name, m in modules.items() if isinstance(m, LoraInjectedLinear)}
    expected = {f"{name}.transformer_blocks.0.{attn}.to_{qkv}"
                for name, m in modules.items() if type(m).__name__ == "SpatialTransformer"
                for attn in ("attn1", "attn2") for qkv in "qkv"}
    assert found == expected and len(found) == 96
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 630272


def toy_encoder():
    enc = FrozenOpenCLIPEmbedderWrapper.__new__(FrozenOpenCLIPEmbedderWrapper)
    nn.Module.__init__(enc)
    enc.model = nn.Module()
    enc.model.token_embedding = nn.Embedding(5, 3)
    enc.modifier_token_id = [4]
    enc.is_modifier_token_learnable = True
    return enc


def test_token_training_and_reload(tmp_path):
    encoder = toy_encoder()
    frozen = encoder.model.token_embedding.weight.detach().clone()
    encoder.enable_modifier_training()
    m = LoRaCrossAttenDiffusion.__new__(LoRaCrossAttenDiffusion)
    import pytorch_lightning as pl
    pl.LightningModule.__init__(m)
    m.cond_stage_model = encoder
    m.cond_stage_trainable = m.inject_unet = m.add_token = True
    m.text_model_type = "openclip"
    m.learn_logvar = m.inject_clip = m.use_scheduler = m.classifier_free_guidance = False
    m.learning_rate, m.update_keys = 3e-5, None
    m.model = nn.Module()
    m.model.diffusion_model = nn.Linear(3, 1, bias=False)
    m.first_stage_key, m.cond_stage_key = "video", "caption"
    m.encode_first_stage = lambda x: x.detach()
    m.get_learned_conditioning = lambda ids, **kw: encoder.embed_tokens(torch.tensor(ids))
    batch = dict(video=torch.ones(1, 4, 4, 2, 2), caption=[[1, 4, 2]], mask=torch.ones(1, 1, 4, 2, 2))
    opt = m.configure_optimizers()
    assert opt.param_groups[0]["lr"] == 3e-5 and opt.param_groups[0]["weight_decay"] == .01
    _, cond, _ = m.get_input_withmask(batch)
    m.model.diffusion_model(cond).sum().backward()
    assert encoder.modifier_embeddings.grad.abs().sum() > 0
    opt.step()
    assert torch.equal(frozen, encoder.model.token_embedding.weight)
    assert not torch.equal(encoder.modifier_embeddings[0], frozen[4])
    ckpt = {"state_dict": m.state_dict()}
    m.on_save_checkpoint(ckpt)
    torch.save(ckpt, tmp_path / "subject.ckpt")
    target = nn.Module()
    target.cond_stage_model = toy_encoder()
    torch.save({"state_dict": {"cond_stage_model.model.token_embedding.weight": frozen[:4]}},
               tmp_path / "base.ckpt")
    load_model_checkpoint(target, tmp_path / "base.ckpt", is_pretrained=True)
    load_model_checkpoint(target, tmp_path / "subject.ckpt")
    restored = target.cond_stage_model.model.token_embedding.weight
    assert torch.equal(restored[:4], frozen[:4])
    assert torch.equal(restored[4], encoder.modifier_embeddings[0])


def test_prior_loss():
    m = CustomDiffusion.__new__(CustomDiffusion)
    import pytorch_lightning as pl
    pl.LightningModule.__init__(m)
    m.parameterization, m.loss_type = "eps", "l2"
    m.only_first_frame = m.learn_logvar = False
    m.l_simple_weight, m.original_elbo_weight = 1, 0
    m.logvar, m.lvlb_weights = torch.zeros(1), torch.ones(1)
    m.apply_model = lambda x, *a, **kw: x
    x = torch.full((1, 4, 4, 2, 2), 3.)
    loss, _ = m.p_losses(x, None, torch.zeros(1, dtype=torch.long), noise=x*0, x_noisy=x,
                         skip_qsample=True, mask=torch.ones(1, 1, 4, 2, 2))
    assert loss.item() == 9
    stub = NS(prior_loss_weight=1., global_step=0, use_scheduler=False,
              log=lambda *a, **kw: None, log_dict=lambda *a, **kw: None,
              shared_step=lambda x: (torch.tensor(x), {}))
    assert CustomDiffusion.training_step(stub, [9., 4.], 0).item() == 13


def toy_model():
    a = torch.linspace(.999, .001, 1000)
    return NS(device=torch.device("cpu"), num_timesteps=1000, betas=torch.ones(1000),
              alphas_cumprod=a, alphas_cumprod_prev=torch.cat([torch.ones(1), a[:-1]]),
              get_learned_conditioning=lambda prompts: torch.zeros(len(prompts), 1),
              decode_first_stage=lambda x: x, eval=lambda: None,
              use_scale=True, scale_arr=torch.linspace(1, .7, 1000))


@pytest.mark.parametrize("k", [0, 5, 50])
def test_algorithm_1(monkeypatch, k):
    model = toy_model()
    model.reset_lora_scale = lambda new_scale: setattr(model, "scale", new_scale)
    trace = []

    def step(self, x, cond, ts, index, **kwargs):
        trace.append((model.scale, index, x.clone()))
        return x+1, x
    monkeypatch.setattr(DDIMSampler, "p_sample_ddim", step)
    out, _ = inference_prompt(model, ["cat"], None, None, k, [1, 1, 1, 1, 1],
                              unconditional_guidance_scale=12., log_every_t=17)
    assert [v[0] for v in trace] == [.4]*k + [.8]*(50-k)
    assert [v[1] for v in trace] == list(reversed(range(50)))
    for before, after in zip(trace, trace[1:]):
        assert torch.equal(after[2], before[2]+1)
    assert torch.equal(out[:, 0], trace[-1][2]+1)


def test_actual_ddim_cfg():
    model = toy_model()
    trace = []
    model.reset_lora_scale = lambda new_scale: setattr(model, "scale", new_scale)

    def predict(x, ts, cond, **kwargs):
        trace.append(model.scale)
        return torch.zeros_like(x)

    model.apply_model = predict
    out, _ = inference_prompt(model, ["cat"], None, None, 5, [1, 4, 2, 2, 2],
                              unconditional_guidance_scale=12.)
    assert trace == [.4]*10 + [.8]*90
    assert torch.isfinite(out).all()


def test_train_real_small_unet(monkeypatch):
    """One subject+prior optimization step without the full VAE or OpenCLIP."""
    import lvdm.modules.attention as attention
    from lvdm.models.ddpm3d import LatentDiffusion
    torch.set_num_threads(1)
    torch.manual_seed(42)
    monkeypatch.setattr(attention, "XFORMERS_IS_AVAILBLE", False)
    cfg = OmegaConf.load("configs/train_customcrafter.yaml").model.params
    u = cfg.unet_config.params
    u.model_channels, u.num_head_channels, u.context_dim = 32, 8, 8
    u.num_res_blocks, u.channel_mult = 1, [1]
    cfg.uncond_prob = 0
    enc = toy_encoder()
    enc.model.token_embedding = nn.Embedding(5, 8)
    enc.enable_modifier_training()
    enc.encode = lambda c: enc.embed_tokens(torch.tensor(c))
    monkeypatch.setattr(LatentDiffusion, "instantiate_cond_stage",
                        lambda m, cfg: setattr(m, "cond_stage_model", enc))
    monkeypatch.setattr(LatentDiffusion, "instantiate_first_stage", lambda *a: None)
    m = LoRaCrossAttenDiffusion(**cfg)
    m.encode_first_stage = lambda x: x.detach()
    m.learning_rate = 3e-5
    # Replace a pretrained backbone with nonzero toy weights.
    with torch.no_grad():
        for param in m.model.parameters():
            if param.ndim >= 2 and not param.any():
                param.normal_(std=.02)
    m._inject_lora()
    opt = m.configure_optimizers()
    def batch(token):
        return dict(video=torch.randn(1, 4, 4, 4, 4), caption=[[1, token, 2]],
                    mask=torch.ones(1, 1, 4, 4, 4))
    m.log = m.log_dict = lambda *a, **kw: None
    loss = m.training_step([batch(4), batch(3)], 0)
    assert torch.isfinite(loss)
    loss.backward()
    assert enc.modifier_embeddings.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for n, p in m.named_parameters() if "lora_up" in n)
    opt.step()


def test_readme_arguments_and_data(tmp_path):
    import shlex
    from pathlib import Path
    from pytorch_lightning import Trainer
    from lvdm.data.customdata_new import MaskBase
    from custom import collate_fn
    text = Path("README.md").read_text(encoding="utf8").replace("\\\n", " ")
    args = text.split(" custom.py ", 1)[1].split("\n", 1)[0]
    parsed = Trainer.add_argparse_args(get_parser()).parse_args(shlex.split(args))
    assert parsed.base_learning_rate == .00003 and not parsed.scale_lr
    assert parsed.with_prior_preservation and parsed.lora
    args = text.split("python pipeline/evaluation/timestep_inference_lora.py ", 1)[1].split("\n", 1)[0]
    infer = inference_parser().parse_args(shlex.split(args))
    assert len(Path(infer.prompt_file).read_text().splitlines()) == 10
    image = next(Path(parsed.datapath).glob("*.jpg"))
    (tmp_path / "list.txt").write_text(str(image))
    data = MaskBase(parsed.datapath, num_frames=4, caption=parsed.caption, size=[32, 48],
                    with_prior_preservation=True, reg_datapath=tmp_path / "list.txt", reg_caption="cat")
    instance, prior = collate_fn([data[0]], True)
    for item in (instance, prior):
        assert item["video"].shape == (1, 3, 4, 32, 48)
        assert torch.equal(item["video"][:, :, 0], item["video"][:, :, 3])
