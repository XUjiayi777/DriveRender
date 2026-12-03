# DriveRender Project Page

Static website for **DriveRender: Geometry-Grounded Few-Step Generative Rendering for Driving Scenes**.

[Project page](https://xujiayi777.github.io/DriveRender/) · [Main repository](https://github.com/XUjiayi777/DriveRender/tree/main) · [arXiv](https://arxiv.org/abs/2611.40556)

## Preview

Run from the `page` branch root, then open http://127.0.0.1:8000/:

```sh
python -m http.server 8000 --bind 127.0.0.1
```

The site loads HTML, CSS, JavaScript, and pre-rendered media. Previewing requires no build step or GPU.

## Content and assets

| Content | Files |
| --- | --- |
| Layout and paper details | `index.html` |
| Animated hero | `assets/driverender-teaser.{mp4,webp}`; [rendering guide](tools/teaser/README.md) |
| Driving videos and thumbnails | `assets/driving-demos/` |
| Camera trajectories | `assets/driving-trajectory.js`, `assets/driving-*-poses.js` |
| Media sources and checksums | [Viewpoint examples](tools/driving-example-scenes.json), [long-horizon examples](tools/long-horizon-scenes.json) |
| RealityView inputs and generated views | `assets/realityview/`; export scripts in `tools/realityview/` |
| Quality and speed chart | `assets/rendering-efficiency.svg` |

Large Viewpoint Changes opens with **Sunlit boulevard**. Long Horizon Video Generation shows four lane-change drives in nuscenes and internal dataset. The examples include Green corridor (33.6 s), Sunny boulevard (33 s), City avenue beneath flyover (31.85 s), and Highway lane change (30 s). Video pairs retain native timestamps, with synchronized seeking and metric camera paths. Run provenance is recorded in [long-horizon-scenes.json](tools/long-horizon-scenes.json).

RealityView presents five input cameras alongside 14B DMD four-step results, with an optional CARLA projection preview. **Night avenue** uses the first 16 seconds of a leftward orbit at the original speed, with matching 16-second input views. The three daytime cases run for 19 seconds, including **Suburban avenue** (Waymo 139). Media provenance and trajectory details are recorded in [source-122-left-16s.json](assets/realityview/orbit/source-122-left-16s.json) and [source-139.json](assets/realityview/orbit/source-139.json).

## Maintenance

- Keep paired videos and camera trajectories aligned in time; preserve source timestamps and durations.
- Record media provenance in the source manifests. Update the relevant `?v=` hashes in `index.html` when replacing assets.
- Check playback, seeking, scene switching, mobile layout, and reduced-motion behavior after changes.
- Deploy GitHub Pages from `page` → `/(root)`, preserving `.nojekyll` and relative asset paths.

## Attribution

The hero uses measured Waymo street points and the Executive Sedan by [vinish.dev](https://vinish.dev/free-3d-models/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), modified in paint, lighting, orientation, scale, and shadow. See the [teaser guide](tools/teaser/README.md) for sources and rendering instructions.

## Citation

If you find our work useful, please consider citing our paper.

```bibtex
@misc{xu2026driverendergeometrygroundedautoregressivegenerative,
  title={DriveRender: Geometry-Grounded Autoregressive Generative Rendering for Driving Scenes},
  author={Jiayi Xu and Zekai Gu and Yingshuang Zou and Jiahao Lu and Ziang Li and Tianyu Liu and Haiping Wang and Wei Wu and Sai-Kit Yeung and Maosheng Ye and Tongyi Cao and Yuan Liu},
  year={2026},
  eprint={2611.40556},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2611.40556},
}
```
