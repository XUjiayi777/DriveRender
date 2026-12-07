# DriveRender: Geometry-Grounded Few-Step Generative Rendering for Driving Scenes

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
</p>

<p align="center">
  <a href="assets/teaser.png"><img src="assets/teaser.png" alt="DriveRender teaser: geometry-grounded, few-step generative rendering for driving scenes." width="92%"></a>
</p>

DriveRender combines explicit geometric conditioning from point-cloud projections with video diffusion priors to synthesize novel driving views. Coverage-aware warping and staged distillation preserve scene structure and temporal coherence in only 1–4 denoising steps, enabling efficient generation along alternative camera trajectories.

## 📰 News

- **07-12-2026:** The code release is under internal review and is expected in late December. Stay tuned!

## 📄 Abstract

Novel-view synthesis (NVS) empowers realistic simulation along alternative camera trajectories in autonomous driving. However, 3DGS approaches continue to struggle with per-scene parameter estimation and restricted visibility under large viewpoint variations. While video diffusion priors offer a promising alternative, the iterative denoising incurs substantial computational costs, and autoregressive generation can lead to accumulating appearance drift over long sequences. In this paper, we present **DriveRender**, a geometry-grounded generative rendering framework for efficient and continuous driving NVS. Our core insight is that explicit geometric conditioning from point-cloud projections strictly constrains scene structure, allowing aggressive denoising step reduction without sacrificing fidelity. Built upon a coverage-aware warping strategy and a staged distillation pipeline, our framework preserves long-horizon temporal coherence with minimal inference steps. Extensive experiments on diverse driving datasets demonstrate that DriveRender achieves high-quality, temporally consistent novel-trajectory synthesis in only 1–4 denoising steps, unlocking efficient data generation for autonomous driving simulation.

## 📋 TODO

- [ ] Release project code and checkpoints.
- [ ] Release additional assets and documentation.

## 📚 Citation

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
