# Animated homepage teaser

The 10-second orbit is rendered from measured Waymo street points, a textured camera frustum, and the Executive Sedan model. The camera, point scan, and light packets use a periodic clock; the scene at 0 and 10 seconds is identical. The car and beams are illustrative. This is an offline renderer; the public page only loads the resulting MP4 and poster.

Prerequisites: Node.js, Python with NumPy, FFmpeg with libx264, and a Playwright Chromium installation. In this directory:

```sh
npm install
npx playwright install chromium
python prepare.py /path/to/Vista4Driving
python -m http.server 8001 --bind 127.0.0.1
```

In another terminal in this directory:

```sh
node render.cjs --video
```

Optional environment variables: `TEASER_CHROME_PATH`, `TEASER_FFMPEG_PATH`, and `TEASER_RENDER_URL`. The renderer writes five sample PNGs and a 1280 × 626, 24 fps H.264 MP4. Copy the MP4 to `../../assets/driverender-teaser.mp4`, convert `sample-0.png` to the WebP poster, and refresh the media hashes in `index.html`.

Point source: `paper/teaser_tjunction149_gold/scene.npz` (190,000 exterior points selected deterministically). RGB surface: `frustum_surface.glb` in the same directory. Car source: `assets/vehicles/vinish_executive_sedan/sedan.glb`, Executive Sedan by [vinish.dev](https://vinish.dev/free-3d-models/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Modifications: silver paint, lighting, orientation, scale, and a contact shadow. Car attribution, license, and modification details are retained in this document.
