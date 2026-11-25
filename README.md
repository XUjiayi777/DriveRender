# DriveRender 项目页

`page` 是静态网站分支。首屏展示论文 *DriveRender: Geometry-Grounded Few-Step Generative Rendering for Driving Scenes* 和 CARLA 城市行车示意。第二节 RealityView 展示同一追车相机下的 RGB 与点云重投影。后续的 Demo、Abstract、Citation 及页脚沿用 ForcingBooster 模板，其中的模型、数据和论文指标属于 ForcingBooster。

在本分支根目录执行以下命令，然后打开 `http://127.0.0.1:8000/`。浏览器直接加载 HTML、CSS、JavaScript 和预渲染媒体，预览时无需 CARLA 或 GPU。

```sh
python -m http.server 8000 --bind 127.0.0.1
```

## 首屏的画面和布局

左侧是论文标题、12 位作者、单位上标及按钮，右侧是在车辆右后方跟拍的车身、街景点云和车前方的 RGB 投影。标题和署名是可选取的 HTML 文字。保持作者顺序、大小写和单位编号与论文一致。机构 1 为 The Hong Kong University of Science and Technology，机构 2 为 DeepRoute。首屏 Demo 按钮跳转到 `#demo`，末尾带 🔥 的橙红色 RealityView 按钮跳转到 `#realityview`。Code、Checkpoints、arXiv 使用原生禁用按钮。顶部 Overview 也是禁用状态。`How it works` 已从导航和正文移除。

- 桌面布局由 `assets/style.css` 的 `.hero-wrap`、`.hero-scene`、`.hero-wrap::after` 和 `.hero-head` 控制。从底到顶依次是右侧媒体、左白右透明的渐变和轻微背景模糊、标题作者及按钮。媒体层宽 78%，文字层宽 50%，两层可重叠。蒙版到页面宽度约 65% 处已透明，为投影面和车身留出清晰空间。
- 视口宽度 ≤940 px 时改为上文下图，取消覆盖渐变，视频按 16:10 整幅居中显示。桌面使用 `object-fit: contain`。重要主体和投影远边应落在画布内。以浏览器实测的左右留白、手机上的文字换行和实际车身大小决定是否调整构图。
- `index.html` 的 `#drive-scene` 提供海报、静音、内联、自动播放和循环。系统开启“减少动态效果”时，`assets/app.js` 暂停首屏视频。项目文字、按钮和页面跳转属于 HTML 层，成片只含驾驶示意。

## 选例与采集

选路线时，在 `fsd` 工作区的 `carla/preview-site` 预览中同时看前视、第三人称和点云。通过 `capture.json` 找到地图、随机种子、出生点和天气，通过 `actor_visibility.json` 筛选有车辆或行人的轨迹，再逐段看前视 RGB。可见数量统计覆盖多路传感器，行人也可能实际在车辆后方。

当前素材来自 `Town10HD_Opt` 市区路口。原验证路线位于 `carla/dataset/validation/validation-Town10HD_Opt-0001/`，使用种子 `573004793`、出生点 `148`。首屏沿用该路线，以 `ClearNoon` 重新采集，太阳方位角 230°、高度角 47°，主车为银灰色 `vehicle.mini.cooper`，高密度交通请求生成 35 辆车、24 名行人。实际生成数、全段可见实例数与单帧中出现的数量应分别统计。

以下命令从 `page` 分支根目录运行。先设置输入记录、独立输出目录和解释器。本机的现有记录可直接进入渲染步骤。

```sh
FSD=/data/zekai/Vista4D_driving
HERO_WORK="$FSD/output/hero-town10"
PYTHON="$FSD/carla/runtime/envs/driverender/bin/python"
RECORD="$FSD/output/page-fold-work/record"
```

重新采集需要安装目标地图的 CARLA 1.0 服务器、匹配的 CARLA Python 客户端和 `fsd` 工作区的 `data/carla`。先用空闲 GPU 和独立 RPC / Traffic Manager 端口启动 Vulkan 离屏实例，再用同一组端口运行以下命令。采集器会加载地图并驱动仿真时钟，输出使用新的目录。

```sh
RECORD="$HERO_WORK/record"
"$PYTHON" tools/hero/capture.py --fsd-root "$FSD" \
  --host 127.0.0.1 --port 2000 --tm-port 2010 \
  --map Town10HD_Opt --seed 573004793 --spawn-point 148 \
  --output "$RECORD"
```

本机可在另一终端用以下命令启动服务器。先设置与上文相同的 `FSD` 和 `HERO_WORK`。用 `nvidia-smi --query-gpu=index,uuid,memory.used --format=csv` 找空闲卡，再按 UUID 对照 `vulkaninfo --summary` 中的 Vulkan adapter 编号，填入 `ADAPTER`。RPC 端口及其后两个端口、Traffic Manager 端口须空闲。采集结束后在这个终端按 Ctrl+C 释放实例。

```sh
export PATH="$FSD/carla/runtime/envs/driverender/bin:$PATH"
export LD_LIBRARY_PATH="$FSD/carla/runtime/vulkan/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$HERO_WORK/ue/cache" "$HERO_WORK/ue/tmp" "$HERO_WORK/ue/config"
export CARLA_CACHE_DIR="$HERO_WORK/ue/cache" XDG_CACHE_HOME="$HERO_WORK/ue/cache"
export XDG_CONFIG_HOME="$HERO_WORK/ue/config" TMPDIR="$HERO_WORK/ue/tmp"
vulkaninfo --summary
# 示例：若所选空闲卡对应 Vulkan adapter 0
ADAPTER=0
bash "$FSD/carla/runtime/Carla-1.0-Linux-Shipping/CarlaUnreal.sh" \
  -vulkan -RenderOffScreen -nosound "-graphicsadapter=$ADAPTER" \
  -carla-rpc-port=2000 "-UserDir=$HERO_WORK/ue"
```

采集以仿真帧同步所有传感器，默认预热 45 帧，然后以 15 fps 采 200 帧。当前素材的 200 帧前视道路类像素占比为 39.6%–50.9%，中位数为 45.4%，可用作城区构图的参照。复采时观察整段车辆是否能持续前进、路口和行人是否进入镜头、车身是否完整。换更陡的路段时另查车前地面坡度。只改镜头的尺寸或俯仰也需要更新标定。后续渲染使用同一帧、同一传感器组的以下数据。

| 输入 | 约定 |
| --- | --- |
| `front/NNNN.jpg` | 前视 RGB，960 × 720，水平视场角 74°，垂直约 58.95°。CARLA 挂点 (1.65, 0, 1.68) 米，俯 5°。保留完整 4:3 画幅，包括近处路面。 |
| `rgb/NNNN.jpg`、`mask/NNNN.png` | 外部观察相机的 RGB 与同分辨率的主车实例蒙版，1280 × 800，水平视场角 66°。CARLA 挂点 (−8, 4.6, 3.8) 米，偏航 −24.5°、俯 10.9°。 |
| `cloud/NNNN.bin` | 每点 9 字节。先读三个小端有符号 16 位整数 XYZ，单位厘米，再读三个 8 位无符号数 RGB。坐标已变到观察相机的 OpenCV 系。 |
| `calib.npz` | `front_k`、`view_k` 均为 (fx, fy, cx, cy)。`front_to_view` 和 `ego_to_view` 为 4 × 4 刚体变换，将各自的坐标变换到观察相机系。相机固定于车身，可共用一组相对标定。 |
| `road-frac.json` | 各帧前视语义分割中道路类像素占比。可用来比较不同路线和前视俯仰。 |

本分支的 `capture.py` 还会写出 `depth/NNNN.png`（观察相机轴向深度，16 位、厘米）、`lidar/NNNN.bin`（原生 CARLA 扫描，含语义标签和 actor ID）、`cloud-counts.json`（每帧 `cloud` 中道路补点前的 LiDAR 点数）、`poses.npz`（逐帧传感器位姿、帧号和时间）、`capture.json`（地图、种子、主车、实际生成的交通参与者和可见实例 ID）。新采集使用全新的输出目录。成功时脚本把同级 `.partial` 目录重命名为最终目录，失败时可在 `.partial` 中检查中断位置。

CARLA 的局部轴是前、右、上。转换后的车体系是前、左、上，OpenCV 相机系是右、下、前。原验证数据的 `cloud-packed` 使用车体系，而首屏记录的 `cloud` 使用观察相机系。若直接复用验证数据，应按帧变换点和相机，补齐观察视角的主车蒙版，再按表中接口读取。

## RGB 投影几何

前摄和观察相机分别决定“画面内容”和“观看示意的机位”。换例子后用内参还原前摄像素射线，用外参在车体系求交，再投回外部观察相机。这样道路标线和行人跨过折线时能连续，近处路面也能进入示意。

- 侧视时，将前摄前方 8.2 米处的竖直面和车体系高度 0.025 米的水平面连成直角。前摄光心约为 (1.65, 0, 1.68) 米，因此竖直面在车体 x≈9.85 米处。各像素沿自己的射线，先遇到路面就贴地，否则贴到竖直面。在此标定中两面的交线投回前摄约在第 432 行，上部约 60% 贴竖面、下部约 40% 贴路面，底行中心落在车体 x≈4.06 米处。
- 正视时，两块纹理取自同一张未裁切的前摄图像。同一个源像素只能映射一次。折线两侧共用端点和纹理坐标，接缝直接由两平面的交线和相机标定计算。换焦距、路面高度、相机姿态或投影距离后应重新求交。固定分割行会使地面出现重复车道线或空白带。
- 俯视时，以前摄光心和朝向确定 **RGB 的覆盖范围**，左右边界由对应的边缘像素射线决定。点云的方位权重也在车体水平面中相对这个朝向计算。两盏前灯的位置只用于生成示意光效。调整灯位时保留原来的 RGB 标定和点云覆盖范围。

## 深度、前灯光晕和点云过渡

首屏要让人从车后方看懂前摄的覆盖区域，也要能看到投影前经过的车辆。渲染时要同时知道彩色点、折面和观察相机之间的深度关系。

1. **先得到可见点云。** 采集使用车顶 2.25 米处的语义 LiDAR，256 线，范围 95 米，垂直角 −31° 至 +47°。主车回波按实例 ID 排除，保留能投到观察 RGB、且与同帧观察深度一致的回波，再用该像素给点着色。车旁的 LiDAR 盲区用观察 RGB-D 的道路语义补点。主车最终用观察 RGB 和同帧实例蒙版合成。
2. **逐像素判定遮挡。** 将点和折面都变到观察相机坐标系，在同一像素比较沿观察相机光轴的深度。使用观察相机的 Z 分量，而沿射线的欧氏距离在图像边缘会系统性偏大。位于折面前的近景回波可以挡住 RGB 投影，位于折面后的回波仍在背景。只在有回波的像素覆盖相应点的足迹。用有车辆或行人横穿的帧检验，尤其留意外轮廓、车窗和投影折线。若用整块车框或者按固定图层先后遮挡，会出现方框或悬浮轮廓。
3. **从前灯照向近处路面。** 两盏灯在车体系（前、左、上）的坐标约为 $(1.775,\,\pm0.807,\,0.869)$ 米。当前 MINI 没有公开的车灯 socket，这两个点由固定正面相机拍摄近光灯开、关的差分定位，再用对应深度和外参反投影而得。前保险杠最前端约在 $x=2.24$ 米，前摄光心则在 $(1.65,\,0,\,1.68)$ 米。光束从两侧灯具向前展开，主要照亮 RGB 折面底部的水平梯形。以后方观察相机看到的车身遮住灯尖与被挡住的光束，仅保留露出车身的低位光晕。换车型时可以用同一方法重新量灯位。
4. **点云按方位连续退场。** 以 RGB 的前视角度为中心，从正前方向侧面缓慢降低点密度、不透明度和饱和度，让同一辆车或同一排路缘上的点逐渐变稀、变淡。保持跨帧选点稳定，减少车辆运动时的闪烁。分别查看近场 RGB-D 补点与 LiDAR 相接的路面、RGB 投影的外轮廓，以及竖面和地面的内部折线。前两处要有平滑的过渡带，内部折线两侧的纹理应连续。

复现当前成片时可从以下参数开始。

| 调整项 | 当前设置与检查方法 |
| --- | --- |
| 前景判深 | `rasterize` 对每个点的抗锯齿覆盖范围逐像素比较。点比该像素的折面近 2.5 至 8 厘米时，遮挡强度平滑增加，抑制同深度路面的闪烁。观察点和 RGB 相交的位置，尤其是车窗、小物体和远处细线。 |
| 投影边缘 | `--feather 0.09` 在源图四边各使用其宽或高的 9% 渐变。贴地的近端也参与羽化，两个接收面之间的折线保持完整。 |
| 两束前灯与地面受光 | 两灯分别向外偏 5°，水平半开角 24°，光束下沿俯 24°。上沿指向竖面与路面的交线，在当前几何下约俯 6°。`Headlight` 用 16 步积分可见光束，地面梯形另叠加边缘柔和、随距离衰减的暖黄色光斑。`--beam-density 0.55` 同时控制体积光和地面受光强度。换灯位先对齐主车原始 RGB 与蒙版，再调亮度。 |
| 灯芯遮挡 | 沿观察相机视线比较灯芯、主车与近景点的深度。若主车表面比灯芯近超过 4 厘米，隐藏该灯芯及其周围光晕。每条观察射线上的体积光也在可见遮挡面处截断。当前后方机位观察到的两个灯芯深度约为 11.49 和 10.83 米，同像素实测车身深度约 8.53 和 10.35 米，因此两个灯芯都应被车体遮住。 |
| 水平角与点云样式 | 当前前视水平半角约 37.1°。以车头方向为 0°，密度、不透明度和饱和度分别从约 23°、30°、17° 开始渐变，各经历 108°、113°、121° 的过渡带。三者的目标范围分别为 100% 到 40%、0.96 到 0.52、100% 到 31%。扫描栅格上的固定噪声和宽 0.44 的平滑采样阈值带让点逐渐变淡，避免相邻方位和连续帧突然少一圈点。改变扫描参数后复核 `sampling_pattern`。 |
| 近处路面 | LiDAR 地面点按附近回波的屏幕覆盖密度降低过度叠加的权重，缓和重复扫描形成的亮暗环。距主车 3.5–6.25 米时，路面合成层逐渐过渡到外围点云。每个 RGB-D 补点另按自身的水平距离加权，4.5 米以内保留，4.5–6.3 米间平滑退至零。检查车轮外侧的地面和远离 RGB 折面的浅色路缘，确认点的疏密、颜色同步变化。 |

离线渲染在 CPU 上运行，使用 NumPy、OpenCV、Numba、Pillow 和提供 libx264 的 FFmpeg。当前片段顺播采集帧 50–199，在片段首尾用约 0.6 秒叠化衔接，并将第 175 帧移到播放起点作海报。换例子时先渲染单帧，逐个调整折面、遮挡和颜色，再确定起点和海报。海报索引需落在选取的连续片段中。

新记录使用 `depth/NNNN.png` 的逐帧观察深度。下面复现旧 MINI 记录的命令显式指定同一车型、同一观察机位的实测主车深度模板。模板为 16 位单通道 PNG，单位厘米，和观察图像同尺寸，配合同帧实例蒙版裁出车身。若记录目录中已有 `ego-depth-cm.png`，渲染器也会自动读取。换车型、改观察位姿、改焦距或图像尺寸后，使用相应记录的逐帧深度或重新量取模板。两者均缺时才使用 MINI 包围盒和逐帧轮廓近似主车表面。

```sh
"$PYTHON" tools/hero/render.py --capture "$RECORD" \
  --ego-depth-template tools/hero/mini-ego-depth-cm.png \
  --output "$HERO_WORK/preview" --preview-frame 50 87 175
"$PYTHON" tools/hero/render.py --capture "$RECORD" \
  --ego-depth-template tools/hero/mini-ego-depth-cm.png \
  --output "$HERO_WORK/media" --loop-start 50 --poster-frame 175 \
  --frames 150 --fps 15 --wall-distance 8.2 --ground-height 0.025 \
  --feather 0.09 --beam-density 0.55
```

预览命令输出各帧 JPEG 和 JSON 诊断。`foreground_non_ground_points` 统计高度超过 0.35 米且比投影内区域近至少 0.12 米的回波。当前案例第 87、175 帧分别有 2,564 和 884 个这样的点。可据此筛选适合检查遮挡的帧，再结合同帧 RGB 或原始语义回波确认物体类别。灯光验收时对照 `headlights` 中每个灯芯的观察深度和同像素的车身深度。`light_fraction` 按水平面、竖面和面外区域分解总光效权重。`max_body_light` 检查不透明车身上的最大光效权重，`floor_light_p50_p90` 衡量水平梯形内部的受光强度。以当前素材作为回归参照，开启灯光与设为 `--beam-density 0` 的 RGB 差值中，第 87 和 175 帧分别有 99.983% 和 99.979% 落在水平梯形，竖面贡献均为零，不透明车身内部的最大颜色变化也为零。

## 首屏媒体与验收

当前首屏交付文件为 `assets/driverender-hero.mp4` 和 `assets/driverender-hero.webp`。网页 MP4 为 1120 × 700，H.264、YUV 4:2:0、无音频、fast-start，15 fps × 150 帧，共 10 秒。1280 × 800 的 WebP 海报与循环的首帧使用相同构图。静态页面通过两个文件加载完整首屏。原始同步记录与采集环境保存在 `fsd` 工作区。

用 FFprobe 核对尺寸、音视频轨、帧率、时长、帧数。验收通过后，在 `page` 工作区根目录执行后两行，把成品复制到页面目录并计算各自的 SHA-256。

```sh
ffprobe -v error -show_entries stream=codec_type,codec_name,width,height,pix_fmt,avg_frame_rate,nb_frames:format=duration \
  -of json "$HERO_WORK/media/driverender-hero.mp4"
cp "$HERO_WORK/media/driverender-hero.mp4" "$HERO_WORK/media/driverender-hero.webp" assets/
sha256sum assets/driverender-hero.{mp4,webp}
```

在 `index.html` 更新 `<source src>` 和 `poster` 路径的 `?v=`，分别填入对应文件哈希的前 12 个十六进制字符。更改 CSS、JS 或 favicon 时同样更新对应的哈希。如果更换镜头或故事内容，同时更新视频的 `aria-label`。在静态 HTTP 预览上检查以下几项。

- 看整段以及循环前后两秒。校对第一帧与海报、前景点遮挡方向、路面与竖面折缝。把开灯与关灯的同帧图放在一起，核对灯光从前灯附近露出、车身能遮住灯尖、车顶和后窗保持原貌。光晕应在车前水平梯形内清晰可见，远端自然淡出，竖面 RGB 上的车辆和行人仍保留原色与细节。
- 桌面、940 px 断点两侧及窄手机各检查一次。标题作者可读且不遮挡主要演示对象，投影不过边，手机无横向溢出。首屏按钮、锚点定位和移动导航开合应仍按上述约定工作。
- 开启系统“减少动态效果”并刷新，确认视频静止。恢复普通模式后检查静音内联播放。浏览器网络面板里应能加载带新哈希的海报和 MP4，两个 Demo 的视频、步数图和拖动对比仍可正常播放。

## RealityView 城市示例

第二节的三个例子来自 `fsd` 工作区的 `carla/preview-site/validation-clips.json`。选用固定的后追相机 6，位于自车后方 9 m、高 5 m，向下俯视 15°。每段取源帧 50–149，按原始 10 fps 播放 10 秒。右卡的上下两半编码在同一视频帧内，分别是同一目标相机的 RGB 和点云重投影，每层 832 × 480。对应源图位于 `carla/dataset/validation/<路段>/cam_6/chase/{frames_src,frames_pc}`。播放器从同一解码帧提取两层，按可拖动的竖直分界线分别显示 RGB 和 warp。下方六个示例框排列成一行，窄屏可横向滚动。前三个城市缩略图可同步切换两张卡片，选中项用边框标出；后三个框显示 `unavailable`。

桌面左、右卡的宽度为 1:2。左卡媒体为 624 × 720，右卡每层为 832 × 480，使两张卡在保留完整画幅的同时等高。窄屏上下排列。左卡以自车为中心，从后斜视角起步，20 秒匀速环绕一圈。观察视角按 20 fps 更新，每个原始点云帧用于两个连续视角。车身几何来自同款 MINI 的 40 个 CARLA 深度视角，车身颜色取本路段同帧的相机 6–10。每圈重复两次 10 秒的源片段，播放器按环绕时间对 10 秒取余来对齐右卡。在右卡回到首帧时，左卡继续转过后半圈。追车相机的小线框固定在车后，随观察方向改变透视。两卡同步播放、暂停和切换城市。右卡左侧为 RGB，右侧为 warp，拖动分界线或使用方向键调整可见范围。

| 城市 | 天气 | 验证样例 |
| --- | --- | --- |
| Eixample | ClearNoon | `validation-Eixample-0001-33e0e8dc3e124f07ed45daf8` |
| Town02 | CloudyNoon | `validation-Town02_Opt-0001-f62709c9c0edd22fff35cc0a` |
| Town10HD | WetSunset | `validation-Town10HD_Opt-0001-622b4b95a3e6815691c0daa7` |

## Demo 和模板内容

以下是原模板中其余章节和示例的维护说明，实验路径相对于 ForcingBooster 研究工作区。

1. Demo: one section title with two subsections (`#interactive`, `#world`). The title, the subsection headers, and the players share one left edge (the player width). Each subsection opens with a thin rule, its heading, and its example count on the right (filled in by `app.js` from `data.js`). Interactive Video Generation: 10 examples; `h3-racing-car` is shown first. Video World Model: 10 LingBot-World examples, one camera action per scene; `lw-studio-back-pan-right` is shown first.
2. Abstract with the two highlights (50% fewer denoising steps; 1.68× generator speedup on Causal Forcing 1.3B, from the main results table in `latex/sec/exp.tex`: generator forward time only, excluding the first chunk and VAE decoding. End-to-end time in the same table is 11.15 s → 8.56 s, about 1.30×).
3. Citation.

Both galleries use the same two-column layout: the current example on the left (generated video left of a draggable divider, its step map on the right with the 1–4 step legend in its label, one shared transport, then the prompt and, for world models, the camera input), and a two-column grid of candidates on the right. The left column stays in view while the candidate list scrolls; below 900 px the player sits above the grid. A player starts muted when it scrolls into view and pauses when it leaves; only one player runs at a time.

The transport ends with a readout for the chunk on screen, shown in the button blue: its mean denoising steps and its speedup, defined as 4 ÷ mean steps (the four-step baseline's denoising steps over this chunk's average; denoising steps only, not wall-clock time). Means are taken over all patches of the chunk's latent frames. Chunks are 3 latent frames for the Causal Forcing / Wan examples and 4 for LingBot-World, and pixel frame `f` belongs to latent frame `(f + 3) // 4`.

The interactive-generation demos start at their second chunk: the first chunk (source frames 0–8) always uses four steps, so it is cut from both the generated video and the step map (frame-exact cut, re-encoded with libx264 CRF 16 / 18; recorded in each example's `source.trim`). World-model demos keep their first chunk.

Sources: 13 examples use their original exit maps (path in `chunkSource.file`); each was checked against the page's step-map overlay and agrees on 100% of patches outside the debug label box. The exit maps of `dragon-flight`, `classroom`, and `decor-store` no longer exist (their links point to removed storage), so their steps are decoded from the step-map overlay with a linear blend model (`overlay = a · preview + b[step]`) fitted on `great-wall` and `toy-display`, which share the same overlay renderer. Cross-validation between those two gives 100% patch accuracy; the 80 patches under the debug label (about 5%) cannot be read and are left out, which shifts chunk means by at most 0.10 in that test. The decoded first chunks come out at exactly 4.0.

## World-model examples

One camera action is kept per scene:

- `great-wall` (official_04), `dragon-flight` (official_00): recorded WASD paths. `classroom`, `decor-store`, `toy-display` (DL3DV): camera paths from the dataset. Prompts are the validation inputs of `logs/0809_lingbot14B_patch-router`, verified against the sha256 in its `inputs/manifest.json`.
- `lw-mine-left`, `lw-cabin-right`, `lw-forest-cave-up`: `outputs/teaservid/1015_lingbot_camera30_pause_resume/`, router checkpoint `logs/0809_lingbot14B_patch-router/router/checkpoint_step_001000`, 832×480, 16 FPS, 96 frames. The camera holds for 1 s, turns 15° over 2 s, pauses 1 s, then turns another 15°. Camera widgets show the rotation direction only (no translation).
- `lw-palace-back-pan-left`, `lw-studio-back-pan-right`: `logs/1107_solarWM_teaser/results/lingbot_router`, 832×464, 24 FPS, 158 frames, seed 42. 45° yaw with a backward dolly, cosine ease-in-out. The joystick follows the per-frame yaw rate from each `trajectory.json`; S is lit while the dolly moves.

Interactive-generation prompts come from `prompts/demos.txt` (matched by the 100-character prefix in each source filename) and, for `running-dog`, the VBench manifest of `logs/0917_cf1b3_adaptive0729_vbench50` (sample `a001`).

Generated videos are remuxed without re-encoding (video stream only, fast-start). Step maps are rendered from the saved exit steps (`exit_maps/*.npz`, `exit_steps.pt`) with the legend palette at 48% over the video (`clean × 0.52 + color × 0.48`), one color per 16×16 patch, pixel frame `f` using latent frame `(f + 3) // 4`.

## H3 interactive examples

`h3-racing-car`, `h3-anime-beach`, `h3-minimal-rocket`, `h3-mars-megastructure` come from `artifacts/h3-videos` (the first four of its five prompts; `prompts.json` holds the original Chinese request and the English prompt). The base videos were generated by MiniMax-H3 with its official sampling (5 s, 16 FPS, 480p). The Wan Causal Forcing router (`Causal-Forcing/logs/0729_dmd_vidprom_adaptive/patch_router_ckpt_001000`) then re-generated every chunk with the clean H3 chunks as history (`run_wan0729.py`, protocol `pure_noise_router_with_t0_GT_history`, first chunk forced to four steps). The page shows `wan/<id>.mp4` (that run's last-step output) from frame 9 on, and a step map rendered from `exitmaps/<id>.pt` (the router's exit steps, 7 chunks × 3 latent frames). The per-chunk means of chunks 2–7 match `later_mean_steps` in `exitmaps/summary.json`.

部署时从 `page` 分支根目录提供静态文件，保留 `.nojekyll` 和相对资源路径。GitHub Pages 的分支部署目录为 `/(root)`。
