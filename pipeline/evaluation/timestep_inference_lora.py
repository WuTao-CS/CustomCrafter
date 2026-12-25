import argparse, os, sys, glob, yaml, math, random
import datetime, time
import numpy as np
from omegaconf import OmegaConf
from tqdm import trange, tqdm
from einops import repeat
from collections import OrderedDict
import torch.nn.functional as F
import torch
import torchvision
from torch import Tensor
from torchvision.utils import make_grid
from torch.utils.data import DataLoader
from pytorch_lightning import seed_everything

sys.path.insert(1, os.path.join(sys.path[0], '..', '..'))
from lvdm.models.samplers.ddim import DDIMSampler
from utils.utils import instantiate_from_config

def load_model_checkpoint(model, ckpt, is_pretrained=False):
    print(f"Loading model from {ckpt}")
    pl_sd = torch.load(ckpt, map_location="cpu")
    if "state_dict" in pl_sd:
        state = pl_sd["state_dict"]
    else:
        state = {k.removeprefix("_forward_module."): v for k, v in pl_sd.items()}
    table_key = "cond_stage_model.model.token_embedding.weight"
    new_key = "cond_stage_model.modifier_embeddings"
    if is_pretrained:
        # Restore every base row. The extended table has extra subject slots.
        base = state.pop(table_key)
        table = model.cond_stage_model.model.token_embedding.weight
        with torch.no_grad():
            table[:len(base)].copy_(base)
    elif new_key in state:
        # Compact subject checkpoint. Legacy checkpoints store the full table.
        rows = state.pop(new_key)
        encoder = model.cond_stage_model
        if len(rows) != len(encoder.modifier_token_id):
            raise ValueError("Subject token count differs from checkpoint")
        with torch.no_grad():
            encoder.model.token_embedding.weight[encoder.modifier_token_id] = rows.to(
                encoder.model.token_embedding.weight)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if not is_pretrained:
        missing_lora = [key for key in missing if ".lora_" in key]
        if missing_lora:
            raise ValueError(f"Missing adapter parameters: {missing_lora[:3]}")
    if unexpected:
        print("Unexpected keys:", unexpected)
    return model

def load_prompts(prompt_file):
    f = open(prompt_file, 'r')
    prompt_list = []
    for idx, line in enumerate(f.readlines()):
        l = line.strip()
        if len(l) != 0:
            prompt_list.append(l)
        f.close()
    return prompt_list

def save_results(prompt, samples, inputs, filename, realdir, fakedir, fps=10):
    ## save prompt
    prompt = prompt[0] if isinstance(prompt, list) else prompt
    path = os.path.join(realdir, "%s.txt"%filename)
    with open(path, 'w') as f:
        f.write(f'{prompt}')
        f.close()

    ## save video
    videos = [inputs, samples]
    savedirs = [realdir, fakedir]
    for idx, video in enumerate(videos):
        if video is None:
            continue
        # b,c,t,h,w
        video = video.detach().cpu()
        video = torch.clamp(video.float(), -1., 1.)
        n = video.shape[0]
        video = video.permute(2, 0, 1, 3, 4) # t,n,c,h,w
        if n>5:
            num_row = 5
        else:
            num_row = int(n)
        frame_grids = [torchvision.utils.make_grid(framesheet, nrow=num_row) for framesheet in video] #[3, 1*h, n*w]
        grid = torch.stack(frame_grids, dim=0) # stack in temporal dim [t, 3, h, n*w]
        grid = (grid + 1.0) / 2.0
        grid = (grid * 255).to(torch.uint8).permute(0, 2, 3, 1)
        path = os.path.join(savedirs[idx], "%s.mp4"%filename)
        torchvision.io.write_video(path, grid, fps=fps, video_codec='h264', options={'crf': '10'})
        

@torch.no_grad()
def inference_prompt(model, prompts, pretrain_path, ckpt_path, mid_step, noise_shape, n_samples=1, ddim_steps=50, ddim_eta=1., \
                unconditional_guidance_scale=12.0, log_every_t=1, save_freq=5, begin_scale=0.4, mid_scale=0.8, downsample=False, res_step=0,neg=False, **kwargs):
    ddim_sampler = DDIMSampler(model)

    batch_size = noise_shape[0]
    ## get condition embeddings (support single prompt and multi-prompts both)
    if isinstance(prompts, str):
        prompts = [prompts]
    cond_list = []
    n_episodes = 1
    for prompt_idx in prompts:
        ## split prompts (if multi-prompts used for each sample)
        sub_prompts = prompt_idx.split('&&')   
        n_episodes = len(sub_prompts)
        cond_list.extend(sub_prompts)
    if any(len(prompt.split("&&")) != n_episodes for prompt in prompts):
        raise ValueError("Use the same number of episodes in each batch")
    cond_episodes = []
    for episode in range(n_episodes):
        batch_cond = []
        for i in range(batch_size):
            batch_cond.append(cond_list[i*n_episodes+episode])
        batch_cond = model.get_learned_conditioning(batch_cond)
        cond_episodes.append(batch_cond)

    if unconditional_guidance_scale != 1.0:
        if neg:
            prompts = batch_size * ["blurry background, blurry picture, Stationary, blurry, low-motion, deformed, lowres, bad anatomy, text, error, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry"]
        else:
            prompts = batch_size * [""]
        uc = model.get_learned_conditioning(prompts)
    else:
        uc = None
    
    # Reuse the last four frames of each episode to start the next one.
    model.eval()
    batch_variants = []
    for _ in range(n_samples):
        episodes = None
        mask = x0 = None
        for cond in cond_episodes:
            samples, _ = ddim_sampler.sample(
                S=ddim_steps, conditioning=cond, batch_size=batch_size,
                shape=noise_shape[1:], verbose=False,
                unconditional_guidance_scale=unconditional_guidance_scale,
                unconditional_conditioning=uc, eta=ddim_eta,
                lora_schedule=(mid_step, begin_scale, mid_scale),
                restart_steps=res_step, downsample_at_switch=downsample,
                mask=mask, x0=x0, clean_cond=False, log_every_t=ddim_steps,
                **kwargs)
            if episodes is None:
                episodes = samples
            else:
                episodes = torch.cat([episodes, samples[:, :, 4:]], dim=2)
            if n_episodes > 1:
                x0 = torch.zeros_like(samples)
                x0[:, :, :4] = samples[:, :, -4:]
                mask = torch.zeros_like(samples[:, :1, :, :1, :1])
                mask[:, :, :4] = 1
        batch_variants.append(model.decode_first_stage(episodes))
    return torch.stack(batch_variants, dim=1), []


def run_inference(args, gpu_num, gpu_no):
    ## model config
    config = OmegaConf.load(args.base)
    model_config = config.pop("model", OmegaConf.create())
    model_config['params']['unet_config']['params']['use_checkpoint']=False        
    if args.lora and args.begin_scale is not None:
        model_config['params']['lora_scale'] = args.begin_scale
    model = instantiate_from_config(model_config)
    assert os.path.exists(args.ckpt_path), "Error: checkpoint Not Found!"
    model = load_model_checkpoint(model, args.pretrain, is_pretrained=True)
    if args.lora:
        model._inject_lora()
    model = load_model_checkpoint(model, args.ckpt_path)
    # model = load_model_checkpoint(model, args.pretrain_path)
    model.eval()
    model = model.cuda(gpu_no)

    ## run over data
    assert (args.height % 16 == 0) and (args.width % 16 == 0), "Error: image size [h,w] should be multiples of 16!"
    ## latent noise shape
    h, w = args.height // 8, args.width // 8
    channels = model.model.diffusion_model.in_channels
    frames = model.temporal_length
    # frames = 64
    noise_shape = [args.bs, channels, frames, h, w]

    realdir = os.path.join(args.savedir, "input")
    fakedir = os.path.join(args.savedir, "samples")
    os.makedirs(realdir, exist_ok=True)
    os.makedirs(fakedir, exist_ok=True)

    started_at = time.time()
    if args.prompt_file:
        ## prompt file setting
        assert os.path.exists(args.prompt_file), "Error: prompt file Not Found!"
        prompt_list = load_prompts(args.prompt_file)
        num_samples = len(prompt_list)
        start = num_samples * gpu_no // gpu_num
        end = num_samples * (gpu_no + 1) // gpu_num
        prompt_list_rank = prompt_list[start:end]

        for indice in tqdm(range(0, len(prompt_list_rank), args.bs), desc='Sample Batch'):
            prompts = prompt_list_rank[indice:indice+args.bs]
            noise_shape[0] = len(prompts)
            batch_samples, _ = inference_prompt(model, prompts, args.pretrain, args.ckpt_path, args.mid_step, noise_shape, args.n_samples, args.ddim_steps, args.ddim_eta, \
                                        args.unconditional_guidance_scale,
                                        cond_tau=args.cond_tau, target_size=args.target_size,begin_scale=args.begin_scale, mid_scale=args.mid_scale, downsample=args.downsample, res_step=args.res_step,neg=args.neg)
            ## save each example individually
            for nn, samples in enumerate(batch_samples):
                ## samples : [n_samples,c,t,h,w]
                prompt = prompts[nn]
                filename = "%04d_randk%d"%(start+indice+nn, gpu_no)
                save_results(prompt, samples, None, filename, realdir, fakedir, fps=8)
    else:
        raise ValueError("Supply --prompt_file with one prompt per line")
    print(f"Saved in {args.savedir}. Time used: {(time.time() - started_at):.2f} seconds")


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--savedir", type=str, default=None, help="results saving path")
    parser.add_argument("--ckpt_path", type=str, default=None, help="checkpoint path")
    # parser.add_argument("--pretrain_path", type=str, default=None, help="pretrain_checkpoint path")
    parser.add_argument("--base", type=str, help="config (yaml) path")
    parser.add_argument("--prompt_file", type=str, default=None, help="a text file containing many prompts")
    parser.add_argument("--n_samples", type=int, default=1, help="num of samples per prompt",)
    parser.add_argument("--ddim_steps", type=int, default=50, help="steps of ddim if positive, otherwise use DDPM",)
    parser.add_argument("--ddim_eta", type=float, default=1.0, help="eta for ddim sampling (0.0 yields deterministic sampling)",)
    parser.add_argument("--bs", type=int, default=1, help="batch size for inference")
    parser.add_argument("--height", type=int, default=320, help="image height, in pixel space")
    parser.add_argument("--width", type=int, default=512, help="image width, in pixel space")
    parser.add_argument("--unconditional_guidance_scale", type=float, default=12.0, help="prompt classifier-free guidance")
    parser.add_argument("--seed", type=int, default=20230211, help="seed for seed_everything")
    parser.add_argument("--cond_tau", type=float, default=1.0, help="",)
    parser.add_argument("--target_size", type=int, default=None, help="", nargs="+")
    parser.add_argument("--mid_step", type=int, default=5, help="")
    parser.add_argument("--res_step", type=int, default=0, help="")
    parser.add_argument("--lora", type=lambda s: s.lower() == "true", default=True, help="is use lora",)
    parser.add_argument("--begin_scale", type=float, default=0.4, help="lora_scale",)
    parser.add_argument("--mid_scale", type=float, default=0.8, help="lora_scale",)
    parser.add_argument("--downsample", type=lambda s: s.lower() == "true", default=False, help="downsample mid",)
    parser.add_argument("--pretrain", type=str, default='checkpoints/videocrafter2/model.ckpt', help="pretrain model path")
    parser.add_argument("--neg", type=lambda s: s.lower() == "true", default=False, help="is use lora",)
    return parser


if __name__ == '__main__':
    now = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    print("@CoLVDM Inference: %s"%now)
    parser = get_parser()
    args = parser.parse_args()

    seed_everything(args.seed)
    rank, gpu_num = 0, 1
    run_inference(args, gpu_num, rank)