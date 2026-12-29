# OS Render 0.3.3 本机验收

这一版把普通请求文件接入持久队列，增加了跨进程的 CUDA 逐帧调度。多 Agent 共用一台机器时，建议共享本地队列根目录。每个客户端保留任务 ID、输入快照、发布清单与实际后端。只有退出码为 0 且收到 `status=done` 时才能消费队列成品。

## 故障与恢复

[上一版](ACCEPTANCE-0.3.2.md) 成品打包后，直接重放无损参考请求与其他 GPU 任务重叠，先后两次出现 `CUDA_ERROR_ILLEGAL_ADDRESS`。现场分别留下 103 和 105 个帧目录，均未通过完整发布检查。监督模式还记录过一次实际工作进程退出，队列从 36 帧继续，补算 84 帧。旧版本遇到回复管道关闭可能把故障归类成输入错误。

0.3.3 解析首张可见设备的 UUID，以操作系统锁协调独立安装与独立队列。Windows 使用同一登录会话内的命名互斥量，Linux 使用同一用户且共享 /tmp 的文件锁。未能解析设备身份时走保守的共用锁。GPU 帧结束后释放，等待期间检查取消和超时。进程退出由系统释放锁。调度范围、等待毫秒数、是否发生争用和 Windows 遗弃锁状态见帧回执 `gpu_admission`。

- Windows 上用 0.3.3 已安装 wheel 的两组进程，同时重放 0.3.2 无损基准包的原请求。每组 120 帧，每帧 1152 × 648、96 spp、20 个采样批次。一路直接渲染，另一路用 `queue run`。两路分别有 117 帧、118 帧记录到争用，均完成输出。
- 队列达到 72 帧后，验收程序核对私有队列中的工作进程 PID、父进程、可执行文件和存活状态，随后中断该测试进程。历史如实记录 `WORKER_LOST`、退出码 97、管道异常和 `retry_scheduled=true`。第二次尝试复用 72 帧，补算 48 帧。三个跟随者拿到相同成品，第五次提交的 `broker_runs` 为 0。
- 两路各核对 89,579,520 个像素。相对上一版基准，最大 8 位通道差均为 4，最差单帧平均绝对差分别约为 0.005075 和 0.005444。沿用既有上限 128 和 1.25。重放允许浮点与采样差异。
- 百万件装配另做 512 帧接管试验。64 帧与 192 帧处各中断一次调度进程，16 个跟随进程最终取得同一份成品。共三次尝试，恢复 192 帧、计算剩余 320 帧，512 帧全部验证，损坏记录已重建。
- 在单幅 Studio 图像内部中断工作进程，复用 7 个采样断点，继续写入 185 个单元，逐通道对照完整渲染的最大误差为零。

限制仍在。上述测试支持本机同卡争用的缓解效果，驱动和原生运行时故障的根因仍未确定。各进程仍可保留自己的显存与上下文，逐帧锁不负责分配显存。共用队列可统一管理工作进程、优先级、重试和内存预算。直接调用进程本身崩溃后需要调用方重新发起。未验证物理多卡、不同登录会话、断电、网络盘、非可信客户端与多主机分布式执行。

## 并发与规模

Windows x64，CPython 3.12，RTX 4060 Laptop GPU，8,188 MiB，驱动 616.87。机器还承担其他开发任务。耗时是本机样本，显卡采样包含整卡活动。CPU 数组库每进程使用一个 OpenBLAS 线程。

| 负载 | 独立核对结果 |
|---|---|
| 32 个提交进程，32,768 次提交 | 合并 31,744 次重复，1,024 个作业均一次成功。10 个 CPU 工作进程与 1 个 GPU 工作进程，128 次 Studio 调用中 127 次命中场景缓存 |
| 32 个不同 Agent 各提交 32 个唯一作业 | 1,024 个作业全部一次成功。两组按输入对应，核对 384 份射线结果、640 张 PNG 和 384 份标签，有效数据 70,189,204 字节完全一致 |
| 同一请求经 12 个 CUDA 客户端提交 | 96 帧只发布一次，独立直算对照 192 份深度及对象数组完全一致，重提无需新调度进程。CPU 另测 6 客户端、24 帧 |
| 100 万实例，1,200 万三角形 | 核验 400 万像素及所有部件的位姿、包围盒和类别。1,024 次 512 × 512 扫描，中位 2.78 ms，P95 为 3.67 ms。4,096 次选点均正确 |
| 8 与 32 个进程共享准备好的场景 | 同一查询与帧摘要一致。载入后的私有内存合计 1.61 与 6.42 GB。首帧中位 2.01 与 5.39 s，热帧中位 3.84 与 7.57 ms。内存合计按十进制计算，未计共享文件页 |
| 每次一件，共 180 次位置更新 | 两次运行均通过含基线在内的 181 次核对，每次更新 46 组中的一组。单独运行的热更新端到端 P50 / P95 为 13.27 / 14.12 ms，与另一批 32 客户端负载重叠时为 46.92 / 350.47 ms |
| 百万件 CUDA Studio 装配 | 120 次单件位移，每次重建 1 组、复用 244 组。中位 0.328 s，P95 为 0.390 s，复位后线性颜色最大误差为零 |
| 16,000 × 16,000 大图 | 16 客户端经中断接管，逐像素核对 2.56 亿像素，解析深度最大误差为零。另由 16 个进程读取 1,048,576 个随机点，每批 256 点的热读 P95 为 0.94 ms，拒绝了损坏的映射文件 |

## 自动观察与交付

- CPU、CUDA 两端各用 48 个随机场景、672 条消息跑完遮挡、剖切、复查、换姿态、过期选点和重合歧义。每端核验 96 次开口，拒绝全部 48 次过期回查，最大单条回执分别为 1,251 和 1,254 字节。
- 19 份 OS Mech 中立包全部通过，CPU 和 CUDA 的 1,313,280 个像素对象编号一致。只读调用 OS Mech 公开主线，紧凑帧像素 (325, 221) 回查到原三角形 843、面 9，网格与 CAD 点间距离约 0.02089147 mm。计量以 CAD 端为准。
- 4,320 × 2,400 剖面核对 1,152,000 个像素中心，显示颜色无差异。4K 产品图以 512 spp 渲染，耗时 33.08 s。固定灯光环拍 120 帧、119 次已编译场景复用，按原首帧灯位会与 78 个相机视锥相交，调整后 360 次灯板与视锥检查均无相交。光路数据来自独立光学导出，展示折射与镜筒外观不用于判定光学性能。
- 同样是每像素 96 个样本，改变采样批次仍可能改变细小高光。对 3 个视角各复测 2 次，2,400,000、6,000,000、12,000,000 样本上限的试验最大通道差分别为 144、147、159，均超过 128。最快的试验帧中位 0.487 s，参考组为 0.706 s。质量筛选保留 4,194,304 上限的 20 批次配置。随包 WebP 用于预览。无损序列及逐帧比较另存，详见 `verification.json` 的 `studio_profile`。
- Windows 从本地锁定 wheel 安装，177 项通过。离线 Linux 虚拟机首次创建和二次复用各核验 1,253 个文件。177 项中 154 项通过、23 项按平台和可选依赖跳过。来宾缺少 `libatomic.so.1`，Linux Studio、Linux CUDA 尚未验收。
- 原独立验收方的 64 项主检查和 19 项补充检查仅调整版本、安装路径、哈希，全部复验通过。原独立复核的 8 组脚本逐字节保持不变，已重新运行。本次属于重放，首次隔离盲测参见 [0.3 验收](ACCEPTANCE-0.3.md)。
- 成品中 `verification.json` 记录安装包、源码和测量摘要，`verification-archives.json` 记录压缩包复核。离线总包旁的 `os-render-0.3.3-acceptance.json` 记录包后复验。正式使用前先从可信来源取得总包摘要。

## 复算

离线安装见 [快速入口](QUICKSTART.md)。队列语义及文件基准路径见 [持久队列](DURABLE.md)。完整包的 `START.json` 提供 `direct_argv` 与 `supervision`。执行成功后使用返回的参数数组 `install.command`，不要拼接 shell 字符串。示例中的每个输出目录都应独立。多客户端提交相同任务时共用队列目录。

~~~text
os-render capabilities queue
os-render queue run work/shared samples/spindle-request.json --agent motion
os-render queue run work/shared samples/reference-request.json --agent studio --retries 2
python -I -B -S examples/check_supervision.py work/cpu --clients 6 --frames 24
python -I -B -S examples/check_supervision.py work/gpu --clients 12 --frames 96 --device cuda
python -I -B -S examples/check_observer.py work/observer --cases 48 --device cuda
~~~

源码包中用装有本版引擎的解释器执行下列实验。实卡单测需设置 `OS_RENDER_GPU_TEST=1` 与 `OS_RENDER_TEST_CUDA=1`。故障试验只中断该实验创建的进程。

~~~text
python -I -B -m unittest discover -s tests -v
python -B -m examples.parallel work/burst --burst --clients 32 --workers 10 --each 32 --copies 32 --submit-size 256 --gpu --ordered-studio
python -B -m examples.parallel work/unique --burst --clients 32 --workers 10 --each 32 --copies 1 --submit-size 32 --gpu --ordered-studio
python -I -B -S examples/check_batch.py work/burst --jobs 1024 --gpu
python -I -B -S examples/compare_batch.py work/burst work/unique work/consistency.json
python -B -m examples.megascene work/mega --frames 1024
python -B -m examples.readers work/mapped --reuse work/mega --readers 32
python -B -m examples.pose_pressure work/moves --reuse work/mega --moves 180
python -B -m examples.studio_assembly work/assembly --reuse work/mega --moves 120
python -B -m examples.large_recovery work/recovery --reuse work/mega --followers 16 --frames 512
python -B -m examples.fault_recovery work/studio-loss --device cuda
python -B -m examples.check_tiles work/tiles --reuse work/mega --clients 16 --scale 16 --interrupt
python -B -m examples.sample_windows work/samples --reuse work/tiles --clients 16 --rounds 256
~~~
