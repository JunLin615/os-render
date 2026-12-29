# 正交大图与跨进程局部读取

`tiled_observation.py` 是 0.3 系列的可选机器客户端。它调用公开的场景库、持久队列、渲染和像素查询接口。在发行目录的 `artifacts.json` 按 `kind=tiled-observation` 找到脚本、摘要、命令和能力发现消息。脚本与本文位于归档旁边，源码包路径为 `examples/tiled_observation.py` 和 `TILED.md`。它们无需写进运行时安装目录。

0.3.2 的单平台 ZIP 也内置脚本和本文。

## 启动约定

先对照可信的发行索引验证脚本 SHA-256。以下命令假设工作目录为发行目录，`PYTHON` 替换成相应的解释器绝对路径。输出为一行 ASCII 转义的 JSON，输入为 UTF-8 JSON，可带 BOM。传文件名或从 stdin 读一条。指定 `--serve` 时通过 stdin 逐行读写 JSONL，错误行后仍可继续，EOF 退出。

- `PYTHON -I -B -S tiled_observation.py` 可在未安装依赖时运行 `{"op":"capabilities"}` 和 `plan`。前者返回 `result.example`，可直接改工作目录和场景后执行。
- 已安装 venv 或 Windows 免安装包的解释器用 `PYTHON -I -B tiled_observation.py --serve --cache-mb 256`。
- `provision.py` 默认的 unpack 布局使用 `PYTHON -I -B -S tiled_observation.py --unpacked RUN_PY --serve --cache-mb 256`。从可信安装返回的 `install.command` 取首项为 PYTHON、末项为 RUN_PY。此选项仅用于引导已校验的本地依赖。
- 在源码环境可用 `python -m examples.tiled_observation --serve`。Python 方法 `examples.tiled_observation.render`、`ImageMap` 和 `Client.request` 无需启动 CLI。启动多进程的入口应有 `if __name__ == "__main__"` 保护。

## 先预估，再选择区域

~~~jsonl
{"op":"plan","root":"out/camera","request":{"scene":{"objects":[{"id":"plate","box":[12,8,1]}]},"camera":{"eye":[0,0,10],"target":[0,0,0],"up":[0,1,0],"span":10},"size":[960,540],"scale":4,"device":"cpu","outputs":["object","depth"]},"tile":[240,135],"group_size":2,"region":[1760,920,2048,1184]}
~~~

1. `plan` 只计算图块和输出数组预算，不载入场景、不创建输出目录。`size` 和 `tile` 单位均为基准像素，`scale` 为正整数。示例最终为 3840 × 2160。所有 ROI 和选点使用放大后的全局坐标。左上为原点，矩形 `[left,top,right,bottom]` 不包含右和下边界。完整图与分块使用同一个正交视锥和像素中心约定。
2. 将 `op` 改为 `render`。大场景推荐传已发布的 `{"store":"...","scene_id":"..."}`，store 为绝对路径。直接传中立 JSON 场景或渲染器支持的本地文件路径时先发布到 `root/scenes`。可用 `agent` 命名调用方。各 Agent 在本机用同一绝对根目录、相同的环境与预算。`root/queue` 是独立的持久队列，`broker` 及外层等待 `timeout` 遵循 DURABLE.md，内层 `request.timeout` 约束一组的执行。
3. 仅派发与区域相交的组。每行从左到右最多 `group_size` 块为一组，默认 4。每组共享一份对象表、一份源场景引用，按块记检查点。区域边界没有写入作业键，重叠的查询可合用作业。去掉 `region` 后可补全同一张图。`accepted` 与 `duplicates` 以作业组计，`rendered_pixels` 是覆盖该请求的组的总像素数，包含重用。崩溃后重发请求可参与接管。已达终态的失败作业需根据错误检查队列并显式重试。
4. 使用 `result.index` 继续读取。只有各组均校验成功且几何、标签、设备后端、通道格式一致，才原子写入该索引。索引文件名为内容 SHA-256。跨进程传此路径即可。保留原目录中 maps、queue 和场景库的相对及绝对位置，不得修改运行中的场景库、作业文件或已发布结果。
5. 预算约束为基准画幅和每个放大图块各不超过 400 万像素，受 `request.max_pixels` 进一步限制。全图最多 4096 块、单次最多 256 组，每组 1 到 64 块。外层 `max_output_mb` 默认 2048 MB，按候选通道最大元素字节数和组像素数保守估计数组体积。该限额未计标签、索引、PNG、头部、文件系统和崩溃暂存开销。工作进程内存、显存和队列总量仍分别由 `request.memory_mb`、`request.vram_mb` 和 `broker.memory_mb` 控制。

## 从索引查询

将 INDEX 改成 `render` 给出的实际路径。稀疏索引仅允许原请求范围内的读取，坐标始终为全局坐标。

~~~jsonl
{"op":"read","index":"INDEX","region":[1900,1060,1940,1100],"outputs":["depth"]}
{"op":"sample","index":"INDEX","pixels":[[1919,1079],[1920,1080],[1919,1079]],"outputs":["object","depth"]}
{"op":"pick","index":"INDEX","pixels":[[1919,1079],[1920,1080]]}
{"op":"project","index":"INDEX","points":[[0,0,0.5]]}
{"op":"stats"}
{"op":"unload"}
~~~

- `read` 流式导出窗口，默认整个索引范围。`result.manifest` 指向 `window.json`，同目录有各通道的 NPY 和清单内的摘要。完成标志是清单，进程中断后忽略没有清单的临时目录。Python `ImageMap(index).read(region,outputs)` 直接返回数组字典，默认限额 128 MB，磁盘导出默认 2048 MB。
- `sample` 按原顺序采集 1 到 65536 个像素，支持重复点。`samples.json` 附有 `pixels.npy` 和各通道文件的校验值。Python `ImageMap.sample` 也可接收形状 (N,2) 的整型 NumPy 数组。每通道结果首维为 N，不生成整幅大图。保留背景编号 -1、NaN、浮点精度和向量尾维。对象编号只适用于同一标签表。需要源对象名与上游身份时用 `pick`。
- `pick` 每次最多 4096 个坐标。依据图块相机和原始几何执行双精度 CPU 回查，保留重复点、歧义候选和未命中。默认 8 个候选，`max_candidates` 取 2 到 128。这里的 `timeout` 按内部子批计。`project` 对 1 到 4096 个毫米坐标返回全局浮点像素中心坐标和正向深度，投影结果可能在索引区域外。两种命令的明细均在 `result.manifest`。
- `--cache-mb` 默认 0，每次重新校验所读通道。传正值后缓存最近一个索引的已验证只读映射，容量按文件大小计算，最多 512 个数组。每个进程有自己的容量，底层为同一组磁盘文件。每次命中核对设备、文件标识、修改和变更时间及大小，变化即重新读完整摘要。仅用于可信、不可变的本地输出。需要每次查验全部所读字节时使用默认值。`stats` 返回打开映射量、校验量和命中数。切换索引或 `unload` 释放引用。
- 错误回复带 `status=error`、`code`、`action` 和 `retryable`。单次文件调用失败退出码 2。`INTEGRITY` 应调查文件完整性。`GROUP_FAILED` 查看错误中的作业编号。等待超时可以重发请求。

## 适用范围和复跑

限定正交 solid，透视、剖面封口、全层相交、贴图 GPU 首交和 Studio 采样不走此客户端。支持的数组为 object、triangle、face、depth、normal、world、weights、rgb、linear。工程 RGB 按单个像素中心取样。CUDA 首交限不透明实体，需要精度或透明物体时选择 CPU。`auto` 可能让大小不同的图块落在不同后端，混用将拒绝发布总索引，可显式固定设备。共面物体或共享边的首交顺序可能随浮点舍入改变，几何归属以回查的状态和候选为准。

源码包内有下列复跑入口。每个测试使用新目录，两个大图测试使用实际 CUDA，末项读取已发布的 16K 结果。`run/mega` 对应 ACCEPTANCE-0.3.md 中的百万实例样本。`run/optic/section.json` 由 `examples.optical` 产生。带 `--interrupt` 的测试只终止自己启动的队列持有进程，末项只在自己新建的测试副本内模拟损坏。不要对业务队列执行故障测试。

~~~text
python -I -B -S examples/check_layout.py examples/tiled_observation.py --cases 4096
python -m examples.check_windows run/chk-cpu --device cpu
python -m examples.check_windows run/chk-cuda --device cuda
python -m examples.check_windows run/chk-section --section run/optic/section.json
python -m examples.check_tiles run/8k --reuse run/mega --clients 16 --scale 8
python -m examples.check_tiles run/16k --reuse run/mega --clients 16 --scale 16 --interrupt
python -m examples.sample_windows run/reads --reuse run/16k --clients 16 --rounds 256
~~~

## 本机实测

同 ACCEPTANCE-0.3.md 的离线安装和单张 RTX 4060 Laptop。压力测试共用 100 万实例、展开 1200 万三角形的同一场景库。大图测量 object 和 depth 两个通道。每轮重新建队列，样本耗时随主机负载变化。

| 范围 | 验收结果 |
| --- | --- |
| 独立标准库进程 | 随机生成 4096 个窗口和 256 个预期拒绝。按首尾像素独立推导整组范围、块数和数组上限，所有回复逐条比对通过。 |
| CPU 与 CUDA，429 × 297 | 非整除末块，4 组局部请求补到 6 组全图，局部组全部重用。各对照同一设备独立渲染的整帧，9 通道中 ID、面、三角形和 RGB 完全相同。世界坐标最大差约 1.52 × 10⁻⁶ mm。每个设备另验证 14 项预期拒绝。 |
| 光机工程剖面，4320 × 2400 | 6 块、7 通道、80 个可见对象。对齐 1440 × 800 原图的 115.2 万个像素中心，RGB 全部相同。6 个点的首交归属发生变化，逐点查明为同深度的重叠光路，两边均标记 ambiguous，前两个候选对象集合一致。 |
| 8000 × 8000 | 16 个进程请求全幅及局部。132 组请求，116 次复用，16 个作业各执行 1 次。64 块中 GPU 建场 1 次、复用 63 次。6400 万个像素的 ID 和深度全部通过，4096 次回查含 2035 个唯一命中，全部反投影通过。 |
| 16000 × 16000，强制中断 | 首个进程已发布 2 组、第 3 组完成 1 块时终止。16 个进程接管，恢复 1 块，148 次组请求共 17 次执行尝试、16 份成品。含启动、接管、校验和客户窗口读取的两轮耗时 33.33 秒、42.53 秒。后一轮整卡显存采样最高 3241 MiB，索引 24121 字节，发布文件约 3.11 GB。 |
| 16K 的独立真值检查 | 逐像素核对 2.56 亿个点，1.68 亿前景和 8800 万背景，编号、深度、未命中全部正确。另查 4096 个像素，含 784 个跨块边缘样本，2371 个唯一命中反向投影均通过，1725 个未命中。 |
| 16 进程连续稀疏读取 | 每进程映射相同的 8 个只读数组，约 192 MB，16 个测试进程读取前后私有字节增量合计约 16 MB。每进程 256 轮、每轮 256 个坐标，逐一核对 1048576 个点。首次校验中位 194.46 ms，热访问中位 0.40 ms、P95 0.77 ms。仅计 sample 方法，未计生成文件与解析核验。另测 20 MB 淘汰和已变更副本的损坏拒绝。 |

上述结果来自本机固定几何和请求。16K 中断属于进程故障测试。CPU 与 CUDA 对比的坐标误差、显存采样和吞吐不能作为任意场景的保证。发行目录的 verification.json 包含结构化汇总。
