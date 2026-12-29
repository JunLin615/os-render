# OS Render 0.3.2 本机验收

运行入口见 [最小机器调用](QUICKSTART.md)。完整包有 `START.json`、`verification.json`、`verification-archives.json` 和 `samples-index.json`。先对照可信的外部摘要，再执行 ZIP。样例、平台包、验证报告均可独立读取。这里只记录本机实测，不承诺其他硬件具有相同速度。

## 环境与安装

- 引擎 wheel 的 SHA-256 为 `38617668981d138b732e516477fe2c69bbaae8c2aca5cd3e664a7891cb79ef16`。从冻结锁文件离线构建两次，内容相同。Windows x64、CPython 3.12.6、32 个逻辑处理器、单张 RTX 4060 Laptop 8188 MiB、驱动 616.87。OpenBLAS 每进程 1 线程。实际部署的 CUDA 首交和 Studio 探针均通过。
- 独立 venv、中文临时路径、真实 GPU 全量回归 170/170，用时 154.35 秒。另在冻结后复核 Windows 便携目录，结果以 `verification.json` 中的 `windows.portable_unittest` 为准。
- 在子进程内屏蔽 GPU，原样执行 README 首组 5 条 JSON 请求和 STUDIO 固定布光示例。自动策略完成 CPU 路径追踪，第二个视角复用编译场景。
- Linux x64 采用本机 QEMU、4 个虚拟 CPU、4096 MiB 内存、Ubuntu 6.8 内核、glibc 2.39 和 Python 3.12.3。无显示设备和网卡。安装和第二次复用均通过。170 项中 147 项通过，23 项跳过，错误与失败均为 0。分别有 10 项需 GPU、11 项需可选 Studio、2 项需 Windows。来宾缺少 `libatomic.so.1`，Linux Studio 和 Linux CUDA 尚未验收。自动选择可以回退到核心，显式要求 Studio 或 CUDA 返回 `SYSTEM_LIBRARY_MISSING`。
- CPU 离线首装 12 个进程同时申请，1 次创建、11 次复用。强制中断解包和修复后，原入口可用。Studio 预验收包核对 2,140 个已安装文件。进程在候选目录写入后被中止，恢复时复用了原目录。损坏的候选被拒绝，三次并发探针失败均未改写已就绪记录。
- 复用原先独立 Agent 提交的 [0.3.0 盲验套件](ACCEPTANCE-0.3.md)，仅更新两份脚本中的路径、版本与摘要。64 个主断言和 19 个补充断言通过。128 条消息含 12 次预期拒绝。这里统计程序回放，未再次组织未知场景盲验。
- 原样复跑独立审核留下的 8 份脚本，核对无效配置是否占用键、停止领取、满载接管、缓存损坏恢复和陈旧帧拒读。200 组随机片元流和 19 帧共 39,653 行投影及可见像素计数均与独立计算一致。脚本和日志的摘要见 `independent_recheck`。

## 并行提交与共享

屏障同步启动各客户端。每轮 1,024 个不同任务含 384 组双精度几何查询、256 帧 CPU、256 帧 CUDA 首交和 128 帧 CUDA Studio。队列有 10 个 CPU 工作进程和 1 个 GPU 工作进程。每个任务只执行一次。三次跨轮核对均比较 70,189,204 字节的标签、颜色和查询输出，差异为 0。

|客户端|每次提交请求数|总提交量|提交调用数|提交完成 s|客户端提交 p50 / p95 s|全部校验完成 s|已编译 Studio 命中|
|---:|---|---:|---:|---:|---|---:|---:|
|32|32，首轮|32768|1024|18.85|10.83 / 15.71|74.36|127|
|32|256|32768|128|10.73|4.04 / 8.15|69.20|127|
|32|32，回测|32768|1024|17.50|10.34 / 14.98|76.87|127|
|16|64，交叉核对|12288|192|5.71|2.88 / 4.22|122.13|127|

短作业吞吐优先时可合并到每次 256 条请求。每批限制 16 MiB。要尽早看到单个结果时可用小批次。后面的 16 进程交叉核对与其他渲染重叠。不同轮次的主机负载有差异。

16 个独立进程还在同一百万实例基线上合计发起 4,096 个独立姿态或查询。4 个 CPU 工作进程、1 个 GPU 工作进程，`share_seconds=120`。每轮 2,048 帧 CUDA、1,024 帧 CPU、1,024 组双精度查询。工程图最多 64 帧为一组，查询独立。三种执行策略都按输入顺序还原并核对全部请求。分组与独立任务、重算与分组之间各比较 8,023,747,735 字节，差异为 0。

|策略|队列任务|对象标签表字节|调度次数|遇到容量限制的客户端|含校验耗时 s|
|---|---:|---:|---:|---:|---:|
|独立任务|4,096|7,344,024,576|1|12|180.26|
|按组保存帧进度|1,072|114,750,384|2|1|202.22|
|失败时重算整组|1,072|114,750,384|1|1|121.29|

分组降低标签存储量 98.44%。重算整组可省去部分帧收据，代价是中断时要补算更多帧。高成本帧应保留帧级进度。详见 [持久队列](DURABLE.md)。

## 百万实例与共享缓存

- 1,000,000 个实例、12,000,000 个三角形。核对全部位姿、类别、边界框和掩码。CUDA 1,024 个 512 × 512 局部视角扫描的 p50 / p95 为 7.38 / 11.99 ms，另一次串行复测为 2.40 / 3.38 ms。每轮各 4,096 个回查无错配。CPU 100 视角为 118.07 / 131.33 ms，400 个回查无错配。扫描耗时不含首次准备。
- 8 个映射读进程加载后私有内存总计 1614.2 MB。各进程共享已准备的只读文件。原生 GPU 场景留在工作进程内，由共用队列代理多个客户端。
- 连续移动一个实例 180 次，更新 46 个首交加速分区中的 1 个，含初态 181 次验证一致。含更新、GPU 操作与回查的中位耗时 20.57 ms。
- 16 个客户端执行 16,000 × 16,000 分块正交渲染。故障注入后共 17 次任务尝试，逐像素验证 256,000,000 个像素。另以 16 个常驻进程核对 1,048,576 个随机采样点。热读每批的 p50 / p95 为 0.40 / 0.74 ms。

## Studio 连续渲染

场景由真实光机示例网格沿 Y 轴重复 8 份，保留一个底板，共 411,650 个三角形。两个独立安装版本按 0.3.1、0.3.2、0.3.2、0.3.1 顺序各启动新进程。每次 8 帧，192 × 120，移动相机，默认跟随灯光，平滑角 25°。两个版本分别合并每次后 6 帧的帧内用时计算中位数。四次都读取了全部 PNG 和线性浮点图，对照第一个进程。变化通道数列为单次 8 帧相对基准的最大值。此场景侧重重复建模开销，倍率不能外推至高采样大图。

|后端|每像素样本|0.3.1 ms|0.3.2 ms|中位耗时比|变化的 RGB 通道数|最大线性误差|
|---|---:|---:|---:|---:|---:|---:|
|CPU|1|865.67|433.00|2.00×|0|0|
|CUDA|4|456.61|24.79|18.42×|0|4.77e-07|

百万实例的 Studio 另用 224 × 144 局部相机、4 个有序样本和固定灯光。每轮含 120 次移动、逐次 CPU 双精度回查和原位复算。首次出图包含原生构建，场景已提前准备和载入。并发轮的初段与其他队列和 Linux 模拟器重叠，串行轮没有同时派发其他 OS Render 压力任务。显存采样为整卡数据。

|负载|首帧 s|换相机 s|换灯光 s|单件移动 p50 / p95 s|恢复最大线性差|整卡峰值 MiB|
|---|---:|---:|---:|---|---:|---:|
|并发|5.922|0.531|0.531|0.58 / 1.81|0|4859|
|串行复测|4.391|0.219|0.313|0.36 / 0.44|0|4707|

相机移动复用全部编译状态，换灯方向复用全部形状。每次移动只重扫 1 个块，重建 1 个形状组，复用其余 244 组。固定灯光时同一场景换相机的基础增量估算由 3904 MB 降到 320 MB。显式显存预算仍约束整个场景。两轮产生的 124 个几何版本摘要逐帧相同。两轮回查最大深度误差 2.72e-15 mm。详见 [固定布光](STUDIO.md)。

## 真实中断与恢复

- 16 个等待客户端共用 512 帧百万实例序列。第 64、192 帧中止调度进程，另破坏检查点。共 3 次尝试，最终发布 1 次，恢复 192 帧，补算 320 帧。已确认 16 个客户端收到同一任务的第 3 次结果。核对了 512 帧，深度最大误差 7.11e-15 mm。
- CUDA Studio 在 1,024 × 672、4 块、每像素 48 个有序样本的渲染中丢失工作进程。恢复 3 个分块采样轮，补算 189 个。线性结果与完整运行的最大差为 0。这项测试覆盖本机进程退出和重新接管，未模拟断电、网络共享盘故障或不可信写入方。
- 多样本批次可能产生不同的浮点舍入。需要固定累计顺序时使用 `ordered_samples=true`。GPU 驱动、硬件、灯光与有效采样计划变化后需重新比较。未在物理多卡机器上测试。

## 图像、回查与自主决策

- 独立标准库程序通过 `capabilities observe` 和 `serve` 检验 48 个随机壳体。每个后端各定位 96 个开口，拒绝 48 次失效选点，验证 48 次辅助剖切不改变自然遮挡，并将 48 组重合件标为歧义。两组视角选择和回查均一致。每组 672 次请求，单次回复最长 1254 字节，未计单独的文件。CUDA 用于扫描与工程帧，命中核验用 CPU 双精度。此项为解析构造的程序测试，和独立盲验回放分别计数。
- OS Mech 公开观察包 `680ba46` 的 19 份输入全部验证，映射命中 19 份。GPU 与 CPU 对比 1,313,280 个像素，实例 ID 差异为 0。只读主线 `47078b5` 的命令行按原始三角形 843 和重心权重回查孔壁，对应精确面 9，网格与 CAD 投影相距 0.02089147 mm。换姿后原选点得到 `stale_observation`。计量仍应使用 CAD 结果。
- 用同一张 800 × 500 基准图分开验证材质和位姿。640 件阵列中只改 `part302` 的材质，210 个 RGB 像素变化，对象和深度变化均为 0。另将它沿三轴平移 [0.625, −0.375, 0.75] mm，解析投影预测的 300 个深度像素与 180 个对象像素全部对应，120 个前后重合位置的深度差为 0.75 mm。其他 399,700 个像素的 10 个通道不变。640 件场景重新投影，4,096 件场景复用 3,072 件的投影。两次复位后完整数组和 PNG 都恢复。
- 百万条科学路径线段由 CPU 与 CUDA 交叉核对，显示差异像素 0，最大线性差 1.33e-15。光机剖面分 6 块生成 4,320 × 2,400 图像，在 1,152,000 个中心位置核对，RGB 改变数 0，6 个同深度歧义保留。光线传播证据来自光学引擎。展示用灯光和折射只说明外观。
- 3,840 × 2,160、512 spp 产品图用时 40.90 秒。相同的 120 个相机位姿分别以相机跟随和固定灯光渲染 1,152 × 648、96 spp 的连续帧。跟随灯光 79.07 秒，累计复用形状组 714 次。固定灯光 80.69 秒，复用已编译场景 119 次。两组都生成 120 张不同的 PNG。整组重复调用均未启动工作进程。两种灯光会改变画面，不作同图性能对比。
- 原先直接固定首个视角的灯位，46 帧出现近黑像素接触边缘，最严重一帧有 507,032 个像素的 RGB 最大值不超过 2。该版已排除。现在 `examples.orbit --fixed` 在启动工作进程前对整段轨迹布灯。每个灯面都至少有一个视锥平面能将其完全分隔，最小间距下界 2.250 mm。另从 CPU Studio 编译场景中取实际矩阵，对三个矩形逐视角裁剪，视锥与灯面相交的视角由 78 个减为 0。相交只代表入镜风险。复核 120 张新 PNG 均无近黑像素接触边缘。另用 192 组不同尺度、比例和帧数的合成数据完成 23,328 次灯面裁剪。直接传入 `studio_rig` 时灯位由调用方控制，自动避让仅用于该环绕示例。
- 选参客户端检查 5,760 种计划、4,096 种决策及 12 个实际并发客户端。12 个客户端合并为 8 个唯一试跑和 1 次正式渲染，其他 11 次正式调用复用结果。再以 120 帧序列做完整 `qualify`。阈值为逐帧平均绝对差 1.25、单通道最大绝对差 128，要求候选耗时至少减少 5%。240 万样本的批次通过画质检查但耗时增加。600 万和 1,200 万的批次速度更快，试跑中单通道误差分别达到 166 和 188，均超过阈值。程序在试跑后只提交了基准成品。最终采用 `reference`，重复调用不需新工作进程。详见 [GPU 选参](PROFILE.md)。
- 额外比较了预览和基准的全部 89,579,520 个像素。相机、几何和采样数相同，预览每批上限为 1,200 万，分 6 轮执行，基准每批上限为 4,194,304，分 20 轮执行。最大逐帧平均绝对差 0.9630，最大单通道差 161，17 帧超过阈值。完整包保留预览及其参数供审阅。逐帧比较使用未编码 PNG，仅针对随相机移动的灯光。

## 复算

在本版源码根目录运行下列命令，使用装有同版本 wheel 和 Studio 的 Python。将 `samples` 指向完整离线包内已解开的样例目录，将 `reference-python`、`current-python` 换成两个已安装版解释器的实际路径。输入与结果目录需分开，每轮使用新的 `run` 目录。压力测试会占用大量临时磁盘、CPU 和显存。推荐分批串行，真实中断脚本只结束自己创建的测试进程。

执行完整 GPU 回归前设置 `OS_RENDER_GPU_TEST=1` 与 `OS_RENDER_TEST_CUDA=1`。

~~~text
python -I -B -m unittest discover -s tests -v
python -I -B -S examples/check_observer.py run/observer-cpu --cases 48 --device cpu
python -I -B -S examples/check_observer.py run/observer-cuda --cases 48 --device cuda
python -I -B examples/check_part_change.py run/changes
python -B -m examples.parallel run/burst --burst --clients 32 --workers 10 --each 32 --copies 32 --submit-size 256 --gpu --ordered-studio
python -I -B -S examples/check_batch.py run/burst --jobs 1024 --gpu
python -B -m examples.megascene run/mega --frames 1024
python -B -m examples.megascene run/solo --reuse run/mega --frames 1024
python -B -m examples.studio_assembly run/assembly --reuse run/mega --moves 120
python -B -m examples.pose_pressure run/moves --reuse run/mega --moves 180
python -B -m examples.readers run/mapped --reuse run/mega --readers 8
python -B -m examples.large_recovery run/recovery --reuse run/mega --followers 16 --frames 512
python -B -m examples.check_tiles run/tiles --reuse run/mega --clients 16 --scale 16 --interrupt
python -B -m examples.sample_windows run/samples --reuse run/tiles --clients 16 --rounds 256
python -B -m examples.fault_recovery run/studio-loss --device cuda
python -B -m examples.branches run/fork --reuse run/mega --side 1000 --clients 16 --workers 4 --jobs 4096 --cooperate --share-seconds 120
python -B -m examples.branches run/grouped --reuse run/mega --side 1000 --clients 16 --workers 4 --jobs 4096 --cooperate --share-seconds 120 --group-size 64 --reference run/fork
python -B -m examples.branches run/replay --reuse run/mega --side 1000 --clients 16 --workers 4 --jobs 4096 --cooperate --share-seconds 120 --group-size 64 --replay-group --reference run/fork
python -I -B -S examples/compare_batch.py run/grouped run/replay run/replay.json --grouped
python -I -B examples/check_studio_motion.py reference-python current-python samples/stage.json samples/orbit-request.json run/compare --device cuda --spp 4 --copies 8 --singleton display/stage
python -B -m examples.orbit samples/stage.json run/orbit --frames 120 --batch 12000000 --spp 96 --vram 3200
python -B -m examples.orbit samples/stage.json run/fixed --fixed --frames 120 --batch 12000000 --spp 96 --vram 3200
python -I -B examples/check_framing.py run/fixed/request.json run/framing
python -I -B examples/check_qualification.py run/orbit run/quality --max-total-samples 18937110528 --max-delta 128 --min-saving 0.05
~~~

复算安装版本的 CPU 对照时切换为 `--device cpu --spp 1`，保留同一批视角。安装和平台范围另见 [安装说明](QUICKSTART.md) 和 [上一版基线](ACCEPTANCE-0.3.1.md)。
