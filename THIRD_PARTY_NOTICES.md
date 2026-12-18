# Third-party notices

- Inference code adapts model loading, Wan networks, diffusion scheduling and
  media/camera helpers from [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)
  (Apache 2.0; see [LICENSE](LICENSE)), reorganized under `driverender` for inference.
- Wan backbone, VAE, text encoder and tokenizer originate from
  [Wan 2.1](https://github.com/Wan-Video/Wan2.1). Downloaded weights retain their own terms.
- The camera-ray helper retains attribution to [AC3D](https://github.com/snap-research/ac3d).
- Raw converters, scene lists and box helpers in `preprocess/` adapt
  [drivestudio](https://github.com/ziyc/drivestudio),
  Copyright (c) 2024 Ziyu Chen, under the [MIT License](preprocess/LICENSE.drivestudio).
  Changes cover imports, CLI, scene selection, multiprocessing, nuScenes paths and
  AV2 track IDs. Waymo files retain additional upstream acknowledgements.
- RealityView's KNN alignment adapts the [local disparity fitting method](https://github.com/SpatialVision/Prior-Depth-Anything/blob/main/prior_depth_anything/depth_completion.py#L262-L400) from Prior Depth Anything with depth boundary filtering and a global scale fallback.
- The occlusion filter follows the inverse-depth test in [MoGe](https://github.com/microsoft/MoGe).
- The [RealityView previews](README.md#camera-trajectories) use the
  [Executive Sedan](https://vinish.dev/free-3d-models/realistic-cars) by vinish.dev
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We painted the car
  black, simplified its shading, and composited it at the ego vehicle's pose using depth testing.

Dataset SDKs and source datasets have separate licenses and access terms.
