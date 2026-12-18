# RealityView

RealityView renders a **follow** shot from behind a moving sedan or an **orbit** around it. The released weights have yet to be trained on RealityView at scale. Treat the results as an early preview.

Run all commands in Bash from the **DriveRender repository root**.

| Starting point | Command | Extra requirements beyond DriveRender and Wan |
| --- | --- | --- |
| [Prepared inputs](#prepared-inputs) | `python -m realityview.inference --input-dir …` | Projected frames, masks and camera poses |
| [Streaming inference](#streaming-inference) | `python -m realityview.streaming` | Raw and converted scene data, Pi3X and sedan mesh |
| [Cache replay](#cache-and-replay) | `python -m realityview.streaming --cache-only` | Matching scene settings and a complete projection cache |
| [Offline preparation](#offline-preparation) | `python -m realityview.prepare` then `python -m realityview.inference` | Streaming assets plus GMOS-S for motion masks |

## Model setup

Follow steps 1–2 under **Setup and Installation** in the [project README](../README.md). Generation requires a BF16-capable NVIDIA GPU. The examples use the **1.3B, 2-step** checkpoint and the Wan 2.1 VAE, text encoder and tokenizer.

```bash
hf download jxugl777/DriveRender 1.3b_2step.safetensors --local-dir checkpoints
hf download Wan-AI/Wan2.1-T2V-1.3B \
  --include 'Wan2.1_VAE.pth' 'models_t5_umt5-xxl-enc-bf16.pth' 'google/umt5-xxl/*' \
  --local-dir checkpoints/Wan2.1-T2V-1.3B
```

For the [released checkpoints](https://huggingface.co/jxugl777/DriveRender/tree/main), use `--model 1.3b --steps 2`, `--model 14b --steps 1`, `--model 14b --steps 2` or `--model 14b --steps 4`. The 14B model looks for Wan files under `checkpoints/Wan2.1-T2V-14B/`. Use `--checkpoint` and `--wan-dir` to override the paths.

## Prepared inputs

If you already have [prepared inputs](#offline-preparation), replace `realityview/examples/argoverse2/161` below with your local scene directory. The first command checks the frames, masks and cameras on CPU. The second generates the first 17 frames. Omit `--max-frames 17` to render the entire clip.

```bash
example=(--input-dir realityview/examples/argoverse2/161 --model 1.3b --steps 2)
python -m realityview.inference "${example[@]}" --dry-run
python -m realityview.inference "${example[@]}" --max-frames 17
```

For the example path above, the video is saved to `outputs/driverender/1.3b_2step/argoverse2_161/generated.mp4`. Use `--output PATH` or `--overwrite` when rerunning. Each prepared directory contains `frames_pc/`, `camera_pose.npz` and `masks.npz`.

## Scene data

For streaming or offline preparation, follow the [dataset conversion guide](../preprocess/preprocessing.md). Set `raw_root` and `processed_root` in the selected YAML to the corresponding directories on your machine. The table uses the guide's layout.

| Dataset and config | Example `--scene` | `raw_root` | `processed_root` |
| --- | --- | --- | --- |
| [Argoverse 2](config/argoverse2.yaml) | `161` or `353` | `data/argoverse2/raw/sensor/train` | `data/argoverse2/processed/train` |
| [nuScenes test](config/nuscenes.yaml) | `000` | `data/nuscenes/raw/v1.0-test` | `data/nuscenes/processed_10Hz/test` |
| [PandaSet](config/pandaset.yaml) | `001` | `data/pandaset/raw` | `data/pandaset/processed` |

AV2 accepts a zero-based [training index](../preprocess/argoverse/data_list/argoverse_train_list.txt) or a log UUID. Use three-digit IDs for nuScenes and PandaSet.

### Pi3X

Install [Pi3](https://github.com/yyfz/Pi3) and download the Pi3X checkpoint once. Skip commands you already ran during setup.

```bash
git clone https://github.com/yyfz/Pi3.git 3rdparty/Pi3
python -m pip install --no-deps -e 3rdparty/Pi3
hf download yyfz233/Pi3X config.json model.safetensors --local-dir checkpoints/Pi3X
```

### Ego vehicle

Download the [sedan mesh](../THIRD_PARTY_NOTICES.md) used for both trajectories.

```bash
mkdir -p checkpoints/realityview
curl -fL https://models.vinish.dev/realistic-cars/executive-sedan.glb \
  -o checkpoints/realityview/sedan.glb
```

## Streaming inference

Streaming overlaps Pi3X reconstruction with DriveRender generation for **one scene per run**. It uses the [scene data](#scene-data), [Pi3X](#pi3x) and [ego vehicle](#ego-vehicle) directly. Skip `realityview.prepare` and GMOS-S.

Run either example from the repository root with BF16-capable NVIDIA GPUs. Both render all 159 frames of Argoverse 2 scene 161 using the `follow` trajectory and the 1.3B two-step checkpoint. Each example uses a separate cache and output directory.

### Single GPU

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

### Two GPUs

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

### Streaming options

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
| `--checkpoint` | Override the DriveRender checkpoint path. Specify both model size and step count for custom filenames. |
| `--wan-dir` | Override the directory containing the Wan VAE, text encoder and tokenizer. |
| `--sampler` | Override the model sampler. Defaults to `euler` for 1.3B and `dmd` for 14B. |
| `--attention-backend` | Select `sdpa` (default), `fa2`, `fa3` or `auto`. |

### Cache and replay

The [window planner](streaming/plan.py) separates real frames from padding. The first window covers 17 frames and subsequent windows cover up to 20 each. For 159 frames, the last window contains frames 157 and 158. With the 1.3B Euler sampler, the generator pads this window with 18 copies of the last frame. Only real frames are cached and written to the video.

Each [NPZ file](streaming/cache.py) stores projected RGB, packed coverage and motion masks, intrinsics and camera poses. Files live under `outputs/realityview/streaming_cache/` by default. AV2 cache paths use the resolved UUID so an index and its UUID share projections.

Older `single_v1` windows lack the ego vehicle mask. Run once without `--cache-only` to build `single_v2` windows alongside them. Use `--overwrite` if the output video already exists.

- **Resume** by rerunning the same command. Pi3X computes only missing windows. Video generation restarts from frame zero to restore its history.
- **Replay** with `--cache-only` to require all windows. A complete cache automatically skips Pi3X even without this flag. Use a new output root when changing the seed.
- **Rebuild** with a fresh `--cache-dir PATH` if you replace data, weights or the mesh in place. Changing the trajectory, frame count or data paths changes the cache key.

This example replays the **two-GPU** cache with a different seed. For the **single-GPU** cache, use `--cache-dir outputs/streaming_single/cache` and `--generation-device cuda:0`.

```bash
python -m realityview.streaming \
  --config realityview/config/argoverse2.yaml \
  --scene 161 \
  --trajectory follow \
  --align-lidar \
  --num-frames 159 \
  --model 1.3b \
  --steps 2 \
  --generation-device cuda:1 \
  --cache-dir outputs/streaming_dual/cache \
  --cache-only \
  --seed 1 \
  --output outputs/streaming_replay
```

### How streaming works

1. [Reconstruction](streaming/reconstruction.py) processes all views at one timestamp together at 504 × 294. CPU workers prefetch the next set of images while Pi3X runs on the current set.
2. [CUDA Graph replay](streaming/graph.py) reduces kernel launch overhead for the Pi3X encoder and decoder. RealityView reuses camera ray embeddings for the fixed camera rig. If Pi3 lacks its native CUDA RoPE2D kernel, RealityView [caches the rotation factors and applies them with Triton](streaming/rope.py). The startup log reports `native` or `cached Triton` automatically.
3. CPU workers project each timestamp's point cloud independently and [composite the sedan](render.py). For both `follow` and `orbit`, only the visible parts of the sedan are marked as moving. LiDAR correction uses valid measurements, including moving regions. A single writer publishes completed windows in order.
4. [Generation](streaming/pipeline.py) starts once the first 17 projections are ready, while a separate process reconstructs later windows. DriveRender receives projected RGB, coverage and the ego vehicle motion mask. It retains its VAE state and generated video history across windows.

## Offline preparation

Use offline preparation for overlapping depth estimates, GMOS-S motion masks and coverage-aware warping across timestamps. Clone [GMOS](https://github.com/Jyxarthur/gmos) into `3rdparty/gmos/` and download the [GMOS-S checkpoints](../README.md#third-party-checkpoints) in addition to the streaming assets. Run both commands with the same scene, trajectory, frame count and alignment settings.

```bash
scene=(
  --config realityview/config/argoverse2.yaml --scene 161
  --trajectory follow --align-lidar --num-frames 80
)
python -m realityview.prepare "${scene[@]}"
python -m realityview.inference "${scene[@]}" --model 1.3b --steps 2
```

Preparation writes inputs under the YAML's `output_root`. If they already exist, run only the inference command. The video is saved to `outputs/driverender/1.3b_2step/<case_id>/generated.mp4`.
