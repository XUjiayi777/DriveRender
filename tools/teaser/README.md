# Animated Homepage Teaser

A 10-second loop of measured Waymo street points, a textured camera frustum, and an illustrative car and light beams. The website loads the exported video and poster.

Requires Node.js, Python with NumPy, FFmpeg with libx264, and Playwright Chromium. Run in this directory:

```sh
npm install
npx playwright install chromium
python prepare.py /path/to/Vista4Driving
python -m http.server 8001 --bind 127.0.0.1
```

In another terminal, run `node render.cjs --video` from this directory. Optional overrides: `TEASER_CHROME_PATH`, `TEASER_FFMPEG_PATH`, `TEASER_RENDER_URL`.

The renderer exports five sample PNGs and a 1280 × 626, 24 fps H.264 MP4. Copy the video to `../../assets/driverender-teaser.mp4`, convert `sample-0.png` to `../../assets/driverender-teaser.webp`, and refresh their hashes in `../../index.html`.

## Sources and License

- Points: 190,000 exterior points selected deterministically from `paper/teaser_tjunction149_gold/scene.npz`; RGB surface: `frustum_surface.glb` in the same directory.
- Car: `assets/vehicles/vinish_executive_sedan/sedan.glb`, Executive Sedan by [vinish.dev](https://vinish.dev/free-3d-models/), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Modifications: charcoal-black paint matched to the RealityView sedan, lighting, orientation, scale, and contact shadow.
