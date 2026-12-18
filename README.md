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

- **07-12-2026:** The code release is under internal review and is expected in late December. Stay tuned!

## 📄 Abstract

Novel-view synthesis (NVS) empowers realistic simulation along alternative camera trajectories in autonomous driving. However, 3DGS approaches continue to struggle with per-scene parameter estimation and restricted visibility under large viewpoint variations. While video diffusion priors offer a promising alternative, the iterative denoising incurs substantial computational costs, and autoregressive generation can lead to accumulating appearance drift over long sequences. In this paper, we present **DriveRender**, a geometry-grounded generative rendering framework for efficient and continuous driving NVS. Our core insight is that explicit geometric conditioning from point-cloud projections strictly constrains scene structure, allowing aggressive denoising step reduction without sacrificing fidelity. Built upon a coverage-aware warping strategy and a staged distillation pipeline, our framework preserves long-horizon temporal coherence with minimal inference steps. Extensive experiments on diverse driving datasets demonstrate that DriveRender achieves high-quality, temporally consistent novel-trajectory synthesis in only 1–4 denoising steps, unlocking efficient data generation for autonomous driving simulation.

## ⚙️ Setup and Installation

**1. Clone the repository and enter the project directory**

```bash
git clone --branch streaming https://github.com/XUjiayi777/DriveRender.git
cd DriveRender
```

**2. Create a Conda environment and install dependencies**

```bash
conda create -n driverender python=3.12 pip -y
conda activate driverender
python -m pip install -r requirements.txt
```

The environment uses PyTorch 2.10 with CUDA 12.8. Run `python scripts/check_environment.py` on an NVIDIA GPU to check imports and BF16 support.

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

**Example**

```bash
hf download jxugl777/DriveRender 14b_4step.safetensors --local-dir checkpoints
hf download jxugl777/DriveRender 1.3b_2step.safetensors --local-dir checkpoints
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

## 🚗 RealityView

### Ego vehicle

Download the [sedan mesh](THIRD_PARTY_NOTICES.md) from the repository root.

```bash
mkdir -p checkpoints/realityview
curl -fL https://models.vinish.dev/realistic-cars/executive-sedan.glb \
  -o checkpoints/realityview/sedan.glb
```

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

**Automatic optimizations.** CPU workers prefetch images and project point clouds in parallel while Pi3X processes all views at each timestamp together at 504 × 294. RealityView uses CUDA Graphs to reduce kernel launch overhead in the Pi3X encoder and decoder. For RoPE2D, it uses Pi3's native CUDA kernel when available or a Triton kernel with cached sine and cosine values.

**Cache reuse.** Rerunning the command reconstructs only missing windows. A complete cache skips Pi3X, even with `--overwrite`. To measure both stages or rebuild after changing the source data or weights in place, use a fresh `--cache-dir`.

For both `follow` and `orbit`, streaming caches a motion mask of the visible ego vehicle. If you have older `single_v1` windows, run once without `--cache-only` to build the new cache.

To replay the cached projections with a new seed, replace `--overwrite` with `--cache-only --seed 1` and change `--output` to `outputs/streaming_replay`.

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
