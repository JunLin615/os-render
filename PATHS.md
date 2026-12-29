# 直接投影科学路径

`paths` 逐批处理已有世界坐标线段，无须建管状三角网格。适合检查光线、粒子轨迹、流线和其他数值仿真输出。每行完全独立，按原始数组行号回查。OS Render 不计算传播、孔径截断、辐射度或机械计量。

## 最小调用

对 `os-render serve` 依次发送以下两行，或将每个对象传给 Python 的 `Session().request(q)`。第二次调用可换进程，不要求保留场景。相机看向原点，投影中心的两条线均贡献颜色，inspect 回复应标记 ambiguous，最近候选为原第 1 行，沿相机前向的深度约 8 mm。

```jsonl
{"op":"paths","out":"out/lines","size":[101,101],"camera":{"eye":[0,0,10],"target":[0,0,0],"up":[0,1,0],"span":10},"segments_mm":[[[-4,0,0],[4,0,0]],[[0,-3,2],[0,3,2]]],"colors":[[1,0,0],[0,0.5,1]],"intensity":[1,0.7],"records":[{"ray_id":"A"},{"ray_id":"B"}],"source":{"study":"crossing"}}
{"op":"paths","out":"out/lines","pixel":[50,50],"layers":2}
```

百万级数组用文件引用。下面的 JSON 可用于 `python -m examples.path_bench` 产生的输入。使用独立输出目录，避免覆盖输入或几何帧。

```json
{
  "op": "paths",
  "segments_mm": "out/path-bench/rays.npy",
  "wavelength_nm": "out/path-bench/lambda.npy",
  "intensity": 0.003,
  "size": [960, 540],
  "camera": {"eye":[0,0,24],"target":[0,0,0],"up":[0,1,0],"span":9},
  "out": "out/path-example",
  "blend": "additive",
  "memory_mb": 384,
  "timeout": 180
}
```

## 输入与预算

| 字段 | 约定 |
| --- | --- |
| segments_mm | 必需，N×2×3，依次为起点和终点的 XYZ。右手世界坐标，毫米，1 到 1,000,000 行。双精度计算，超大整数和超过 float64 表达精度的差值会丢失精度。 |
| colors | 线性 RGB 三元组或 N×3 数组，有限非负。优先于波长着色。 |
| intensity | 非负标量或 N 元数组，默认为 1。作为显示增益乘以线性颜色，零值仍算几何覆盖。 |
| wavelength_nm | 正标量或 N 元数组。缺省颜色时按 380 至 780 nm 的示意色表插值，范围外用灰色；两者均无时用青蓝色。未采用色匹配函数或光谱响应。 |
| source、records | 可选来源对象和每行一个的原始记录列表。records 最多 8192 行，两者合计 JSON 编码最多 2 MB。大规模场景可记录来源数据集 ID，通过 segment 回查原表。 |
| blend、background、exposure | 默认 additive，或 opaque。background 是线性 RGB。exposure 以档为单位，范围 -100 至 100。显示时缩放信号、合成底色、裁剪至 [0,1] 并编码为 sRGB。 |
| camera、size、near_mm | 与工程帧共享 eye、target、up、span、perspective 和标准 view 约定。默认自动构图、640×480。沿相机前向裁剪的近面默认 1e-9 mm。 |
| depth_frame、overlay | 指向工程 render 的文件夹，要求 storage=npy 且包含 depth。自动锁定该帧的相机和尺寸。如也传 camera、size，必须与已解算参数相等。overlay=true 另要求 rgb，用对应 PNG 作显示底图。 |
| memory_mb、max_pixels、timeout、cancel | 默认 1024 MB、100 万像素、120 秒。上限 400 万像素。cancel 指向调用方创建的取消标志文件。超时和取消在各批与主要 I/O 阶段检查，不能立即中止一个正在进行的文件写入。 |

前四个数值字段支持 NumPy 数组、实数 .npy 文件路径和小型 JSON 数组。内联列表长度最多 8192，.npy 支持大小端，禁用对象反序列化。路径相对于调用进程。渲染期间请保持输入不变。默认用 CPU，每次请求一幅图。不要附加 scene、patch、views、timeline、region 或 clip。需要多角度时可分别调用，或使用内存作业池分配不同输出目录。持久队列不接收可变的路径数组。

内存预算先考虑输入数组字节数、屏幕缓冲与显示转换，再限制每批的源行数和像素条带数。估算不包含解释器、调用方对象、所有文件系统缓存或底层库的额外开销，不是操作系统级 RSS 硬限制。无论线段多长，都不会构造 N×宽×高的相交表。耗时受线段覆盖的像素数影响很大。成品额外写入每行 88 字节的来源快照，以及每像素约 53 字节的数值平面。写入中或失败时会留下 .paths-incomplete，查询将拒绝读取；请用原请求重算。

## 像素语义和回查

- 先在相机空间按近面和四个侧面裁切，保留原始段参数区间。沿投影变化最大的轴分条，在每条中检查跨越的像素格。每条线在单个格子最多产生一次贡献，经过很短的格内区间也保留。格子坐标从左上角开始，整数位置表示像素中心。通常只计有正投影长度的交段，边界上的直线分配至坐标增大一侧，视口最外缘夹至末格。投影退化成点时取较近端。
- 采样位置为格内投影区间的中点，透视下按逆深度校正，再映射回原段参数。sample_mm = start_mm × (1 − parameter) + end_mm × parameter。它可以偏离像素中心射线。深度测试使用样本前向距离，小于或等于参考表面深度时保留，参考深度为 NaN 代表背景。透明面仍以工程深度图首层遮挡，不模拟透射、散射或折射。
- additive 累加测试通过的所有行。opaque 采用最近样本，精确同深时显示原行号最小的一个。发生同深并列或加法混合时，查询给出 ambiguous 及 representative。不得将代表值当作唯一真实命中。无覆盖时返回 miss。
- 默认查询只读取像素所在校验块及代表行所在的原始行块。layers 可设为 1 至 128，大于 1 且存在多个贡献者时，按块复扫来源快照，只访问目标像素对应的投影条带，按深度和原行号列出 candidates。opaque 下也可以查看更远且通过外部深度测试的行。truncated 表示还有更多候选。默认 context_bytes=4096，超限时记录与来源转为 paths.json 内的引用，再缩短候选列表。
- 每次投影的 source.npy 快照自包含。原输入后续更名、移动、覆盖都不会改变既有查询。像素索引和来源行按块记录 SHA-256，读取时拒绝被改写的块。此校验用于意外变更检测，不提供身份认证。

| 文件 | 内容 |
| --- | --- |
| paths.json | os-render/paths/1，已解算相机、来源、可选记录、预算批大小、校验值和统计 |
| source.npy | N×11 小端 float64，依次为起点 XYZ、终点 XYZ、未乘强度的线性 RGB、强度、波长 nm，缺失波长记 0 |
| segment.npy、parameter.npy、depth.npy | H×W 原始零基行号、原段参数和前向距离 mm。背景为 -1、NaN、NaN |
| mask.npy、count.npy、front_count.npy | 覆盖布尔值、通过深度测试的段数和与最近深度完全相同的段数 |
| linear.npy、rgb.png | H×W×3 线性信号与显示图。linear 不含曝光、背景或叠加底图，亮度未按穿过像素的几何长度加权 |

## 可选 CUDA 合成

- device 默认 cpu，无须 Dr.Jit。安装 Studio 可选依赖后，device=cuda 使用 Dr.Jit CUDA 的双精度原子操作，需要支持双精度原子加法的设备。显式 cuda 不可用或预算不足时会报错。device=auto 在少于 262144 行时保守选择 CPU，大批量且预算足够时尝试 CUDA，缺依赖或后端初始化失败则用原快照回退 CPU。返回 backend、fallback 和 vram_estimate_mb。该阈值是经验策略，每段长度和遮挡也会影响实际得益。
- 两条执行路径共享 CPU 上的双精度裁剪、亚像素覆盖、深度测试和源参数。CUDA 对按批传入的样本并行归约，先确定最小深度，再统计该深度的并列数并取最小原行号，最后仅由获选行写入对应参数。ID、计数和深度不做颜色处理。多贡献者的线性颜色使用浮点原子加法，加法顺序可能不同，不能保证每一位或恰在舍入边界的显示值都相同。严格固定加法顺序时请使用 CPU 并锁定批次和内存预算。像素查询在 CPU 读取同一索引。
- 显存预检使用 256 MB 上下文余量，加每像素 112 字节、每批条带 384 字节和每批源行 64 字节，vram_mb 默认 1024。预检不强制限制驱动缓存、其他进程或系统总占用。每批完成后同步，避免积压整幅图的临时片段。
- 单次同机配对实测为 Windows x64、RTX 4060 Laptop、Dr.Jit 1.6.0。命令为 `python -m examples.path_compare --segments 1000000`，另一次传 100000。每次在新进程内对相同输入先运行 CPU 再运行 CUDA，计时含文件读取、快照、回查校验、PNG 写出和首次 CUDA 初始化，不含输入生成。10 万段 CPU 0.744 秒，CUDA 0.929 秒。100 万段 CPU 5.919 秒，CUDA 4.354 秒，端到端约 1.36 倍。百万段的 Dr.Jit CUDA 分配峰值 60,031,040 字节，不含上下文和驱动，预检估算 367 MB，对照进程峰值工作集 351,494,144 字节。
- 两组对照的 segment、depth、parameter、mask、count、front_count 全部逐值一致，RGB 均无变化像素。百万段线性信号最大绝对差 1.33×10⁻¹⁵。默认回归不要求显卡，设置环境变量 OS_RENDER_TEST_CUDA=1 后可同时检查透视、跨批并列、不透明、加法和全裁除场景。

## 复测记录

```text
python -m unittest discover -s tests -p test_paths.py -v
python -m examples.path_bench
python -m examples.path_fixture PATH_TO_ARCHIVE --out out/double-gauss-paths
```

实测 Windows x64、Python 3.12.6、NumPy 2.5.5。启用可选 CUDA 的十一项测试通过，包含 297 条随机线段在两种相机下逐像素和独立线段矩形求交比较，另检查跨端序、子像素覆盖、深度测试、相机锁、重叠、分块、校验失败、超时与取消。

- 百万合成段使用种子 20261228，在 960×540 下投影 18,252,897 个样本，覆盖 172,428 个像素。一次实测含快照、回查索引和出图 7.1696 秒，约 139,478 段/秒，进程峰值工作集 119,271,424 字节。生成输入另耗 0.2397 秒。像素 (548,274) 有 1329 个贡献者，复扫取前四个约 1.17 秒，行号为 534937、66355、915476、723083。该示例为合成曲线，不能据此推断光学性能或长线段场景的吞吐。
- 真实适配例只读 OS Mech 的 os-mech-observations-680ba46.zip 内 examples/double_gauss/double_gauss_rays.json。原始数据记录 39 个发射、6 个光学截断，提供 33 段 z=40 至 68 mm 的轨迹。仅绘制这 33 段，保留来源与 BULK_LOSS_NOT_ESTABLISHED 警告。全部波长 550 nm，颜色用于区分 -5°、0°、+5° 视场。1280×768 实测 0.167 秒，覆盖 24,007 个像素。(101,383) 回查原第 26 行 plus5_03、plus5#0.3，与交付记录一致。原始归档与生成图均不随代码提交。
