<h1 align="center">DriveRender: Geometry-Grounded Few-Step Generative Rendering for Driving Scenes</h1>

<p align="center">
  <a href="https://github.com/XUjiayi777">Jiayi Xu</a><sup>1,2,*</sup>, <a href="https://scholar.google.com/citations?user=Y8AU3RkAAAAJ&amp;hl=en">Zekai Gu</a><sup>1,*</sup>, <a href="https://heiheishuang.xyz/">Yingshuang Zou</a><sup>1</sup>, <a href="https://scholar.google.com/citations?user=cRpteW4AAAAJ&amp;hl=zh-CN">Jiahao Lu</a><sup>1</sup>, <a href="https://openreview.net/profile?id=~Li_Ziang3">Li Ziang</a><sup>1</sup>, <a href="https://scholar.google.com/citations?user=NAt3vgcAAAAJ">Tianyu Liu</a><sup>1,2</sup>,<br>
  <a href="https://hpwang-whu.github.io/">Haiping Wang</a><sup>1</sup>, <a href="https://openreview.net/profile?id=~Wei_Wu37">Wei Wu</a><sup>2</sup>, <a href="https://scholar.google.com/citations?user=16iMMwwAAAAJ&amp;hl=en">Sai-Kit Yeung</a><sup>1</sup>, <a href="https://scholar.google.com/citations?user=gg51qZYAAAAJ&amp;hl=zh-CN">Maosheng Ye</a><sup>2</sup>, <a href="https://scholar.google.com/citations?user=eLh6WMAAAAAJ&amp;hl=en">Tongyi Cao</a><sup>2</sup>, <a href="https://liuyuan-pal.github.io/">Yuan Liu</a><sup>1,‡</sup>
</p>

<p align="center">
  <sup>1</sup><a href="https://hkust.edu.hk/">The Hong Kong University of Science and Technology</a> &nbsp;&nbsp;
  <sup>2</sup><a href="https://www.deeproute.ai/en">DeepRoute</a>
</p>

<p align="center">
  <sup>*</sup> Equal contribution &nbsp;&nbsp;
  <sup>‡</sup> Corresponding author
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.40556"><img src="https://img.shields.io/badge/arXiv-2611.40556-b31b1b?style=flat" alt="arXiv: 2611.40556"></a>
  &nbsp;&nbsp;
  <a href="https://xujiayi777.github.io/DriveRender/"><img src="https://img.shields.io/badge/Project-Page-e6733e?style=flat" alt="Project Page"></a>
  &nbsp;&nbsp;
  <a href="https://huggingface.co/jxugl777/DriveRender/tree/main"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?style=flat" alt="Hugging Face weights"></a>
</p>

<p align="center">
  <a href="assets/teaser.png"><img src="assets/teaser.png" alt="DriveRender teaser: geometry-grounded, few-step generative rendering for driving scenes." width="92%"></a>
</p>

DriveRender synthesizes driving videos along new camera trajectories in just 1–4 denoising steps. It projects 3D points into each target view to guide a video diffusion model, keeping scene geometry and appearance consistent across frames.

## 📰 News

- **19-12-2026** 🎉 We’ve released the first version of the code and model weights! We’d love for you to try DriveRender, especially [**RealityView**](#-realityview), where you can follow a moving car or orbit around it. We plan to release the training code and tools for building datasets in a future update.
- **07-12-2026:** The code release is under internal review and is expected in late December. Stay tuned!

## 📄 Abstract

Novel-view synthesis (NVS) empowers realistic simulation along alternative camera trajectories in autonomous driving. However, 3DGS approaches continue to struggle with per-scene parameter estimation and restricted visibility under large viewpoint variations. While video diffusion priors offer a promising alternative, the iterative denoising incurs substantial computational costs, and autoregressive generation can lead to accumulating appearance drift over long sequences. In this paper, we present **DriveRender**, a geometry-grounded generative rendering framework for efficient and continuous driving NVS. Our core insight is that explicit geometric conditioning from point-cloud projections strictly constrains scene structure, allowing aggressive denoising step reduction without sacrificing fidelity. Built upon a coverage-aware warping strategy and a staged distillation pipeline, our framework preserves long-horizon temporal coherence with minimal inference steps. Extensive experiments on diverse driving datasets demonstrate that DriveRender achieves high-quality, temporally consistent novel-trajectory synthesis in only 1–4 denoising steps, unlocking efficient data generation for autonomous driving simulation.

## ⚙️ Setup and Installation

**1. Clone the repository and enter the project directory**

```bash
git clone https://github.com/XUjiayi777/DriveRender.git
cd DriveRender
```

**2. Create a Conda environment and install dependencies**

```bash
conda create -n driverender python=3.12 pip -y
conda activate driverender
python -m pip install -r requirements.txt
```

Generation requires a BF16-capable NVIDIA GPU. We tested PyTorch 2.10 with CUDA 12.8. Run `python scripts/check_environment.py` to check BF16 support, fused RoPE and the selected attention backend.

<details>
<summary>Optional FlashAttention installation</summary>

DriveRender can use PyTorch SDPA with the base dependencies. To install [FlashAttention](https://github.com/Dao-AILab/flash-attention) for the visible GPU, run the following from the repository root. Building the extension requires a C++ compiler and a CUDA toolkit with `nvcc`.

```bash
python scripts/install.py --attention-only
python scripts/check_environment.py
```

The installer reuses an existing package or builds FA3 for Hopper and FA2 for other supported GPUs. To request a specific build, add `--attention fa3` or `--attention fa2`. Local builds stay under `.envs/attention/`. The FA3 build targets BF16 inference with a head dimension of 128.

</details>

For the [RealityView example](#example), skip step 3. Download the [1.3B, 2-step checkpoint](#-checkpoints) and [shared Wan files](#shared-wan-files).

**3. Set up third-party tools**

```bash
git clone https://github.com/yyfz/Pi3.git 3rdparty/Pi3
python -m pip install --no-deps -e 3rdparty/Pi3
git clone https://github.com/Jyxarthur/gmos.git 3rdparty/gmos
```

Skip this step if you already have prepared inputs.

## 🤗 Checkpoints

| Model | Download | Local directory |
| --- | --- | --- |
| [DriveRender 14B](https://huggingface.co/jxugl777/DriveRender/tree/main) | [1-step](https://huggingface.co/jxugl777/DriveRender/resolve/main/14b_1step.safetensors) · [2-step](https://huggingface.co/jxugl777/DriveRender/resolve/main/14b_2step.safetensors) · [4-step](https://huggingface.co/jxugl777/DriveRender/resolve/main/14b_4step.safetensors) | `checkpoints/` |
| [DriveRender 1.3B](https://huggingface.co/jxugl777/DriveRender/tree/main) | [2-step](https://huggingface.co/jxugl777/DriveRender/resolve/main/1.3b_2step.safetensors) | `checkpoints/` |

**Note:** DriveRender has not yet been trained on RealityView data at scale. Both the released model weights and the RealityView results generated with them should be considered an **early preview**.

Run **one** command matching your model and step count. The lane change examples use **14B, 1 step** and the RealityView examples use **1.3B, 2 steps**.

```bash
hf download jxugl777/DriveRender 14b_1step.safetensors --local-dir checkpoints
hf download jxugl777/DriveRender 14b_2step.safetensors --local-dir checkpoints
hf download jxugl777/DriveRender 14b_4step.safetensors --local-dir checkpoints
hf download jxugl777/DriveRender 1.3b_2step.safetensors --local-dir checkpoints
```

### Shared Wan files

Both 1.3B and 14B use the same Wan 2.1 VAE, UMT5 text encoder and tokenizer. Download these files **once** for all models and step counts.

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B \
  Wan2.1_VAE.pth models_t5_umt5-xxl-enc-bf16.pth \
  google/umt5-xxl/spiece.model google/umt5-xxl/tokenizer.json \
  google/umt5-xxl/tokenizer_config.json google/umt5-xxl/special_tokens_map.json \
  --local-dir checkpoints/Wan2.1
```

### Third-party checkpoints

| Model | Download | Local directory |
| --- | --- | --- |
| Pi3X | [Pi3X](https://huggingface.co/yyfz233/Pi3X/tree/main) | `checkpoints/Pi3X/` |
| GMOS-S | [GMOS-S proposer](https://drive.google.com/file/d/1SAyc4maUcpZNgpHjkKN9jxyrHkVp2JBq/view?usp=sharing) · [Pi3 encoder](https://huggingface.co/yyfz233/Pi3/resolve/main/model.safetensors) · [SAM 2.1 Hiera-L](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt) | `checkpoints/gmos/` |

```bash
# Pi3X
hf download yyfz233/Pi3X config.json model.safetensors --local-dir checkpoints/Pi3X

# GMOS-S
mkdir -p checkpoints/gmos
python -m pip install gdown
gdown 1SAyc4maUcpZNgpHjkKN9jxyrHkVp2JBq -O checkpoints/gmos/gmos-s.pth
hf download yyfz233/Pi3 model.safetensors --local-dir checkpoints/gmos
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt \
  -o checkpoints/gmos/sam2.1_hiera_large.pt
```

## 🗂️ Dataset preprocessing

See the [preprocessing guide](preprocess/preprocessing.md) for raw dataset downloads, SDK setup and conversion commands for each split.

## 🎬 Inference

### Lane changes &nbsp;<a href="https://huggingface.co/datasets/jxugl777/DriveRender-Waymo-Shifts"><img src="https://img.shields.io/badge/Dataset-30363D?style=flat&amp;logo=huggingface&amp;logoColor=FFD21E" alt="Hugging Face dataset" align="middle"></a>

#### Fixed-offset examples

Use a negative `--shift-m` for left and a positive value for right.

| Example | Left shift (−) | Right shift (+) |
| --- | --- | --- |
| [±3 m](examples/shift_3m.json) | `001`, `087`, `123`, `178`, `183` | `074` |
| [±4 m](examples/shift_4m.json) | `025`, `093` | `139`, `152`, `155` |

```bash
hf download jxugl777/DriveRender-Waymo-Shifts --repo-type dataset \
  --include '*.tar' --local-dir data
tar -xf data/driverender_shift_3m.tar -C data
tar -xf data/driverender_shift_4m.tar -C data
```

DriveRender **14B** supports 1, 2 or 4 steps.

**Single scene.** Omit `--scene` to render all scenes with the selected offset.

```bash
# Left 3 m and right 4 m
python inference.py --shift-m -3 --scene 001 --model 14b --steps 1
python inference.py --shift-m 4 --scene 139 --model 14b --steps 1
```

**Batch.** Save all six 3 m examples (five left, one right) to a separate directory.

```bash
python inference.py --cases examples/shift_3m.json --model 14b --steps 1 \
  --output outputs/driverender/14b_1step_3m
```

Each case saves `generated.mp4` and `run.json` in `<output>/<case_id>/`. The default output directory is `outputs/driverender/14b_<steps>step/`.

#### Dynamic lane changes

**DriveRender 14B · 1 step** on Waymo. The camera moves about 3.5 m into the adjacent lane.

<p align="center">
  <a href="assets/waymo_lane_changes.webp"><img src="assets/waymo_lane_changes.webp" width="100%" alt="Six Waymo scenes. The top row shows left lane changes in scenes 093, 178 and 183. The bottom row shows right lane changes in scenes 155, 139 and 152."></a>
</p>

## 🚗 RealityView

### Ego vehicle

For streaming or offline preparation, download the [sedan mesh](THIRD_PARTY_NOTICES.md). Skip this step for the [example](#example).

```bash
mkdir -p checkpoints/realityview
curl -fL https://models.vinish.dev/realistic-cars/executive-sedan.glb \
  -o checkpoints/realityview/sedan.glb
```

### Example

We provide four ready-to-run RealityView examples with precomputed orbit trajectories.

```bash
python -m realityview.inference --config realityview/config/examples.yaml \
  --scene 161 --model 1.3b --steps 2
```

Set `--scene` to `161`, `353`, `000` or `001`. Omit it to run [all four scenes](realityview/config/examples.yaml).

### Streaming inference

Set `raw_root` and `processed_root` in the dataset YAML.

Run either example from the repository root with BF16-capable NVIDIA GPUs. Both render all 159 frames of Argoverse 2 scene 161 using the `follow` trajectory and the 1.3B two-step checkpoint. Each example uses a separate cache and output directory.

#### Single GPU

**GPU 0** runs both Pi3X reconstruction and DriveRender generation.

```bash
python -m realityview.streaming \
  --config realityview/config/argoverse2.yaml \
  --scene 161 \
  --trajectory follow \
  --align-lidar \
  --num-frames 159 \
  --model 1.3b \
  --steps 2 \
  --reconstruction-device cuda:0 \
  --generation-device cuda:0 \
  --cache-dir outputs/streaming_single/cache \
  --output outputs/streaming_single \
  --overwrite
```

**Output video**

```text
outputs/streaming_single/streaming/argoverse2/161/follow_f159_single_rope_graph/generated.mp4
```

#### Two GPUs

**GPU 0** runs Pi3X reconstruction and **GPU 1** runs DriveRender generation.

```bash
python -m realityview.streaming \
  --config realityview/config/argoverse2.yaml \
  --scene 161 \
  --trajectory follow \
  --align-lidar \
  --num-frames 159 \
  --model 1.3b \
  --steps 2 \
  --reconstruction-device cuda:0 \
  --generation-device cuda:1 \
  --cache-dir outputs/streaming_dual/cache \
  --output outputs/streaming_dual \
  --overwrite
```

**Output video**

```text
outputs/streaming_dual/streaming/argoverse2/161/follow_f159_single_rope_graph/generated.mp4
```

For a quick test, set `--num-frames 17` or append `--dry-run` to preview the schedule on CPU.

#### Streaming options

| Option | What it controls |
| --- | --- |
| `--config` | Dataset YAML with the raw and processed data paths. Defaults to `realityview/config/pandaset.yaml`. |
| `--scene` | One scene per run. Use a training index or log UUID for Argoverse 2 and a three-digit ID for nuScenes or PandaSet. |
| `--trajectory` | `follow` stays behind the vehicle. `orbit` circles it. Defaults to the YAML setting. |
| `--align-lidar` / `--no-align-lidar` | Enable or skip KNN depth correction using LiDAR. The supplied configs enable it by default. |
| `--num-frames` | Number of synchronized timestamps to render. Minimum 17, default 80. |
| `--model` / `--steps` | Always specify `--steps` to match the checkpoint. Use `--model 1.3b --steps 2` for the released 1.3B weights. For `14b`, choose 1, 2 or 4 steps. |
| `--reconstruction-device` | GPU for Pi3X. Defaults to `cuda:0`. |
| `--generation-device` | GPU for DriveRender. Defaults to `cuda:0`. Set to `cuda:1` to split the work across two GPUs. |
| `--projection-workers` | Number of CPU threads for point cloud projection. Defaults to 6. |
| `--cache-dir` | Root for reusable projection windows. Defaults to `outputs/realityview/streaming_cache/`. |
| `--cache-only` | Skip reconstruction and fail if any required window is missing. |
| `--output` | Video output root. Defaults to `outputs/driverender/<model>_<steps>step/`. The command adds the scene and trajectory subdirectories. |
| `--overwrite` | Replace an existing video after generation succeeds. Keeps cached projections. |
| `--seed` | Random seed for video generation. Defaults to 0. |
| `--dry-run` | Print paths, cache hits, window ranges and padding without loading weights or writing files. |

### Engineering optimizations

- Batched camera views and [parallelized point-cloud projection](realityview/streaming/reconstruction.py).
- Added [automatic attention selection](driverender/models/wan_video_dit.py) (FlashAttention-3 → FlashAttention-2 → SDPA).
- Replaced FP64 RoPE with [fused FP32 RoPE](driverender/models/fused_rope.py) and cached rotation tables.
- Enabled [`torch.compile` and CUDA Graphs](driverender/acceleration.py) by default. Only the latent and timestep need updating between denoising steps.
- [Cached text keys and values](driverender/models/wan_video_dit.py) per clip and point-cloud, history and reference embeddings per window.
- Limited final-layer attention queries to output video tokens while keeping all keys and values.
- [Prefetched the next window](driverender/rollout.py) for prepared inputs and complete projection caches.
- [Cached VAE state across windows](driverender/rollout.py) and skipped decoding padding-only groups.
- Added optional [LightVAE 2.1](driverender/loading.py) support for decoding alone or both encoding and decoding.

<details>
<summary>Inference options and LightVAE</summary>

For short clips, try `--no-compile-dit --no-dit-cuda-graph` to reduce startup time. Use `--attention-backend sdpa --no-fused-rope` to also disable FlashAttention and fused RoPE.

```bash
hf download lightx2v/Autoencoders lightvaew2_1.safetensors --local-dir checkpoints
```

Wan 2.1 is the default. LightVAE can soften fine details. Use `--vae light-decoder` to keep the Wan encoder or `--vae light` to replace both encoder and decoder. Set `--light-vae-path PATH` for a custom [LightVAE 2.1](https://huggingface.co/lightx2v/Autoencoders/tree/main) checkpoint.

</details>

#### Projection cache

Pi3X reconstructs only missing windows, even with `--overwrite`.

- **Replay** with `--cache-only --seed 1 --output outputs/streaming_replay`.
- **Rebuild** with a fresh `--cache-dir` after replacing data or weights in place.
- **Upgrade** `single_v1` caches by running once without `--cache-only`.

### Camera trajectories

The clips below show two different camera trajectories.

| Forward-facing follow | 360° orbit |
| :---: | :---: |
| [![Camera staying behind the sedan as it drives forward](assets/av2_161_follow.webp)](assets/av2_161_follow.webp) | [![Camera rising and circling the sedan](assets/av2_161_orbit.webp)](assets/av2_161_orbit.webp) |

### Visual Comparisons Across Different Checkpoints

<p align="center">
  <a href="assets/av2_353_checkpoints.webp"><img src="assets/av2_353_checkpoints.webp" width="100%" alt="360° orbit around the ego vehicle in Argoverse 2 scene 353. The top row shows the point cloud and 1.3B results at 2 and 4 steps. The bottom row shows 14B results at 1, 2 and 4 steps."></a>
</p>

### Visual Comparisons Across Different Datasets

<p align="center">
  <a href="assets/datasets.webp"><img src="assets/datasets.webp" width="100%" alt="DriveRender 1.3B results at 2 steps. The top row shows Argoverse 2 scenes 161 and 353 and nuScenes scene 000. The bottom row shows PandaSet scenes 001, 058 and 099."></a>
</p>

## 📝 Citation

If you find **DriveRender** useful for your research or applications, please consider citing our paper.

```bibtex
@article{xu2026driverender,
  title={DriveRender: Geometry-Grounded Autoregressive Generative Rendering for Driving Scenes},
  author={Xu, Jiayi and Gu, Zekai and Zou, Yingshuang and Lu, Jiahao and Li, Ziang and Liu, Tianyu and Wang, Haiping and Wu, Wei and Yeung, Sai-Kit and Ye, Maosheng and Cao, Tongyi and Liu, Yuan},
  journal={arXiv preprint arXiv:2611.40556},
  year={2026}
}
```

---

## 🤝 Acknowledgements

Our codebase is built upon [Vista4D](https://github.com/Eyeline-Labs/Vista4D), [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), [Pi3](https://github.com/yyfz/Pi3), and [GMOS](https://github.com/Jyxarthur/gmos). Our data preprocessing pipeline is adapted from [drivestudio](https://github.com/ziyc/drivestudio). We also gratefully acknowledge [Wan 2.1](https://github.com/Wan-Video/Wan2.1), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [Prior Depth Anything](https://github.com/SpatialVision/Prior-Depth-Anything), and [MoGe](https://github.com/microsoft/MoGe) for their excellent work!

## 📄 License

DriveRender's original source code is licensed under the [Apache License 2.0](LICENSE). Model weights and datasets are subject to their respective terms. For third-party code and assets, see the [third-party notices](THIRD_PARTY_NOTICES.md).
