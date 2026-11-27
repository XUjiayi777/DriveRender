# DriveRender 项目页

`page` 是静态网站分支。首屏展示论文 *DriveRender: Geometry-Grounded Few-Step Generative Rendering for Driving Scenes* 和真实街景点云 teaser，接着展示 Abstract、大视角变化示例、Long Horizon、渲染质量与速度、RealityView，最后为 Citation。RealityView 位于 Citation 之前：左侧 Input 展示五路原始相机画面，右侧固定展示 14B DMD 四步生成结果，不提供模型切换。

在本分支根目录执行以下命令，然后打开 `http://127.0.0.1:8000/`。浏览器直接加载 HTML、CSS、JavaScript 和预渲染媒体，预览时无需 CARLA 或 GPU。

```sh
python -m http.server 8000 --bind 127.0.0.1
```

## 首屏的画面和布局

左侧保留论文标题、12 位作者、单位及按钮；右侧显示白底循环动画：银色轿车、稀疏街景点云、金色相机视锥和住宅 RGB 场景。视角在真实三维场景中轻缓环绕，视锥内的光束和点云扫描连续变化，10 秒后平滑回到起点。动画是说明性场景展示。

- `assets/driverender-teaser.mp4` 为 1280 × 626、24 fps、10 秒、无音轨的 H.264 MP4，启用 fast-start。`assets/driverender-teaser.webp` 为同一场景的首帧。
- 动画使用 `Vista4Driving/paper/teaser_tjunction149_gold/scene.npz` 的实测外围点云和 `frustum_surface.glb` 的 RGB 投影面，车模来自 vinish.dev 的 Executive Sedan（CC BY 4.0，修改银色车漆、灯光和摆放），署名与许可信息保留在本仓库文档中。源码与导出说明位于 `tools/teaser/`。
- 桌面恢复原首屏的融合布局：底层为当前场景动画，中间是 `.hero-wrap::after` 的左白右透明渐变和 2.5 px 毛玻璃模糊，最上层为标题、作者和按钮。`.hero-head` 占 48%，`.hero-scene` 占 64%，并保留轻微左移。按当前宽幅场景的车身位置调整蒙版，在页面宽度约 59% 处完全透明。视口宽度 ≤940 px 时上文下图，关闭覆盖渐变，媒体按原始比例显示。
- 首屏静音自动循环，右上角可暂停/播放。开启系统“减少动态效果”时默认暂停；离开首屏或切到其他标签页时暂停，返回时遵循用户此前的暂停选择。
- 原 CARLA 视频与生成工具仍保留，下面的采集文档描述此前视频的制作过程。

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
- 开启系统“减少动态效果”并刷新，确认视频静止。恢复普通模式后检查静音内联播放。浏览器网络面板里应能加载带新哈希的海报和 MP4，两组驾驶示例的 RGB、相机轨迹和示例选择可同步工作。

## RealityView

RealityView 默认展示 Waymo 152 的真实道路 orbit；顶部按钮可切换到 CARLA 的 RGB 与点云投影预览。

RealityView 的三个 CARLA 例子来自 `fsd` 工作区的 `carla/preview-site/validation-clips.json`。选用固定的后追相机 6，位于自车后方 9 m、高 5 m，向下俯视 15°。每段取源帧 50–149，按原始 10 fps 播放 10 秒。右卡的上下两半编码在同一视频帧内，分别是同一目标相机的 RGB 和点云重投影，每层 832 × 480。对应源图位于 `carla/dataset/validation/<路段>/cam_6/chase/{frames_src,frames_pc}`。播放器从同一解码帧提取两层，按可拖动的竖直分界线分别显示 RGB 和 warp。下方六个示例框排列成一行，窄屏可横向滚动。前三个城市缩略图可同步切换两张卡片，选中项用边框标出；后三个框显示 `unavailable`。

桌面左、右卡的宽度为 1:2。左卡媒体为 624 × 720，右卡每层为 832 × 480，使两张卡在保留完整画幅的同时等高。窄屏上下排列。左卡以自车为中心，从后斜视角起步，20 秒匀速环绕一圈。观察视角按 20 fps 更新，每个原始点云帧用于两个连续视角。车身几何来自同款 MINI 的 40 个 CARLA 深度视角，车身颜色取本路段同帧的相机 6–10。每圈重复两次 10 秒的源片段，播放器按环绕时间对 10 秒取余来对齐右卡。在右卡回到首帧时，左卡继续转过后半圈。追车相机的小线框固定在车后，随观察方向改变透视。两卡同步播放、暂停和切换城市。右卡左侧为 RGB，右侧为 warp，拖动分界线或使用方向键调整可见范围。

| 城市 | 天气 | 验证样例 |
| --- | --- | --- |
| Eixample | ClearNoon | `validation-Eixample-0001-33e0e8dc3e124f07ed45daf8` |
| Town02 | CloudyNoon | `validation-Town02_Opt-0001-f62709c9c0edd22fff35cc0a` |
| Town10HD | WetSunset | `validation-Town10HD_Opt-0001-622b4b95a3e6815691c0daa7` |

### Waymo orbit 与多视角 GT

Real-world orbit 提供 Waymo 152、183 两个场景，固定展示 14B DMD 四步生成结果，不提供模型切换。切换场景时保留当前时间和播放状态。左侧 Input 将前左、正前、前右、侧左、侧右五路原始相机画面按车身方位排列，右侧 RealityView 展示生成的新视角。两路视频均为 10 fps、19 秒，网页加载后同步静音自动播放，即使 RealityView 尚未滚动到视口也会启动；用户可用同一个播放与进度控制暂停、继续或拖动，切换场景保留播放状态。播放器在播放期间校正时间偏差，切到其他标签页时暂停。

页面资源位于 `assets/realityview/orbit/`，`source.json` 记录模型、输入路径与帧数。源素材在 Vista4Driving 工作区；从 `page` 分支根目录运行以下命令可重新导出：

```sh
python tools/realityview/export_waymo152_orbit.py \
  --vista-root /mnt/public-data-a1/user/jiayixu/projects/Vista4Driving \
  --ffmpeg-bin /mnt/public-data-a1/user/jiayixu/anaconda3/envs/vista4d/bin/ffmpeg
```


## 驾驶示例

Large Viewpoint Changes 仅展示 Waymo，共 15 个案例。默认首例为 Dusk intersection，与原首例 Palm-lined boulevard 互换；其余案例位置保留，重新导入素材时也保留当前顺序。保留原有五个视频，并添加本地 `8765` Driving View Lab 的 M4 栏的 10 个完整案例（移除与首例同场景的 152），来自 `Vista4Driving/experiments/s3_14b_m4_dmd_step1000/`，配置为 14B、DMD、4 步、seed 0。取 `FreeVS/baseline_compare/dist/experiments.json` 的 `samples[].clips.m4` 和对应 `gt`，从 `media/experiments_full/` 原样复制视频，保留 198 / 199 帧、10 fps、19.8 / 19.9 秒及原始编码。网页卡片只显示缩略图和一个简短场景下标，没有数据集标签、长描述或额外元信息。播放器显示当前时间与总时长；Large Viewpoint Changes 的当前秒数可直接输入，按 Enter 或离开输入框即可跳转（支持 0.1 秒）。点击或拖动进度条时，两路视频暂停并共同定位，待双方解码完成后按原状态继续播放或保持暂停。

相机动画从每个 M4 案例的 `input_metadata.jsonl` 所指定 `camera_pose.npz` 导出，使用实际源相机和目标相机矩阵。这批实验是在整段行驶轨迹上保持左／右 3 米或 4 米平移，不额外编造变道起止或返回轨迹。视频来源、相机文件、推理配置与校验值记录在 `tools/driving-example-scenes.json`。

| 场景 | 页面下标 | 横向偏移 |
| --- | --- | --- |
| 001 | Residential street | 左 3 米 |
| 025 | Wide urban intersection | 左 4 米 |
| 074 | Palm-lined junction | 右 3 米 |
| 087 | Freeway traffic | 左 3 米 |
| 093 | Sunlit boulevard | 左 4 米 |
| 123 | Dusk intersection | 左 3 米 |
| 139 | Palm-lined residential street | 右 4 米 |
| 155 | Suburban bus stop | 右 4 米 |
| 178 | Tree-lined boulevard | 左 3 米 |
| 183 | Divided urban avenue | 左 3 米 |

重新导入同一批视频、缩略图和位姿：

```sh
python tools/export_waymo_m4_examples.py \
  --lab-root /mnt/public-data-a1/user/jiayixu/projects/FreeVS/baseline_compare/dist \
  --ffmpeg-bin /mnt/public-data-a1/user/jiayixu/anaconda3/envs/vista4d/bin/ffmpeg
```

Long Horizon Video Generation 暂时隐藏，导航入口同步隐藏；原有五个 nuScenes 连续驾驶例子及其资源保留，移除章节的 `hidden` 属性并恢复导航即可重新展示。两节分别通过 15 张、5 张示例卡切换场景；两路视频和中央相机轨迹同步播放。两侧视频以 4:3 居中裁剪，蓝框与金框分别对应源相机和目标相机。轨迹与相机线框限制在画布内，底部保留控制栏空间。

## 渲染质量与速度

Citation 前面的图表使用论文实验表 `tab:efficiency` 的十组推理时间和 FVD。对数横轴为秒数，实验设置为在一张 NVIDIA H20 上生成 121 帧，耗时不含 VAE 编解码。图表资源为 `assets/rendering-efficiency.svg`。

部署时从 `page` 分支根目录提供静态文件，保留 `.nojekyll` 和相对资源路径。GitHub Pages 的分支部署目录为 `/(root)`。
