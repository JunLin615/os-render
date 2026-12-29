# OS Render 0.3.0 · 多进程与硬件验收

本次测试面向纯无头的本机 Agent。工程核心使用 CPU，Studio 和 CUDA 可选。入口见 [快速启动](QUICKSTART.md)、[场景共享](STORE.md)、[持久队列](DURABLE.md) 和 [观察协议](OBSERVE.md)。

**被测 wheel 的 SHA-256** 为 `7da0f54e7eceb8d826b5859a18a70679fffd25a73b0aa949c533f72d3ad8565f`。同一源码、构建器与 SOURCE_DATE_EPOCH 下本机构建两次一致。以下主数据来自离线安装的这一版，历史对照单列。Windows 11 x64，CPython 3.12.6，32 个逻辑处理器，约 64 GiB 内存，单张 NVIDIA GeForce RTX 4060 Laptop GPU 8188 MiB，驱动 616.87。NumPy 2.5.5、Pillow 13.0、trimesh 5.2.6、manifold3d 4.0、Mitsuba 3.10、Dr.Jit 1.6。设置 `OPENBLAS_NUM_THREADS=1`。共享开发机同时有其他工作，以下均为实测样本，不保证其他负载的延迟。

## 离线安装与返回值

发布目录的 `artifacts.json` 给出相对文件名、平台、大小、SHA-256 与参数数组。使用可信本机文件。CPython 3.12 x64 可将 `provision.py`、清单和相应 ZIP 放在同一目录，调用以下入口。可加 `--index-sha256 HASH` 对照另行取得的清单摘要。规划阶段使用临时目录，未写入安装目标。

~~~text
python -I -B -S provision.py --plan --device cpu
python -I -B -S provision.py --env runtime --device cpu
python -I -B -S provision.py --env runtime --device cuda
~~~

- `cpu` 默认选择 5 个 wheel 的核心包，`cuda` 与 `auto` 默认选择 8 个 wheel 的 Studio 包。`cuda` 要求设备验证成功。`--profile studio --device cpu` 可运行离线路径追踪。默认 `unpack` 可以在同一目标下保留多版。需要解释器环境时用 `--layout venv` 和另一个独立目录。
- 读取唯一的 stdout JSON，退出码为零、`status=ready` 后，使用 `install.command` 后接 `capabilities`、`serve` 或 `queue client ROOT`。无 Python 的 Windows x64 机器可解压 win64 ZIP，执行 `.\python.exe -I -B -S verify_runtime.py --device cpu` 后使用 `command`。可用 cuda 替换 cpu。对照可信来源的存档摘要后再启动任何脚本。
- 12 个独立进程同时向同一空目录安装核心，1 次创建、11 次复用，共 20.282 秒。依次损坏启动器和延迟导入模块，自动修复两次，每次重新验证 1,256 个文件，下一次复用成功。Studio 独立 venv 实测创建与复用，核对 2,139 个文件、210,600,407 字节。Windows 上可选 LLVM 初始化有 stderr 警告，实际核心、scalar_rgb、CUDA 首交与 cuda_ad_rgb 路径追踪的探针均成功。

## 百万实例的计算与取证

使用同一盒形资产构造 1,000 × 1,000 阵列，1,200 万个展开三角形。在单一场景库建立不可变场景、几何与 BVH，后续进程按句柄加载。该规则阵列适合实例化和局部更新，不能外推到百万个互不相同的网格。

|操作|观测值|验证方法|
|---|---|---|
|首次发布、准备、重新映射|2.948、8.868、0.912 秒|几何包 664,000,096 字节，行索引 26,287,184 字节，空间索引 130,285,888 字节|
|CUDA 数据集 2,000 × 2,000|5.103 秒，回复 785 字节|400 万个 ID 与 uint32 掩码逐像素匹配，最大深度误差 0 mm，逐项检查百万个姿态、框和类别|
|CUDA 目标扫描 512 × 512|1,024 次 p50 2.029 ms，p95 2.750 ms|每次 4 个目标，共 4,096 次匹配。每次只回读 96 字节目标数据，不含 JSON|
|CPU 双精度批量选点|4,096 点首次 0.628 秒，热态 0.277 秒|分别映射及复用空间索引，全部逐点复核|
|单件运动、GPU 数据和 CPU 回查|180 次移动，首次 244.75 ms，热态总计 p50 14.65 ms、p95 19.03 ms|初始与后续 181 个状态全部吻合。46 个加速分区中更新 1 个，单盒更新 8 个顶点|

首次移动需要建立反向索引。运动耗时包含 patch、GPU 数据检查和几何查询，不含向磁盘持续写全通道图片的成本。扫描与实际成品写盘、逐像素可见性统计是不同操作。

同场景 CPU 版 400 万像素 ID、掩码也全对，最大深度误差 4.55 × 10⁻¹³ mm，数据集耗时 5.836 秒。100 次扫描 p50 103.79 ms、p95 113.76 ms。两种设备各自完成 4,096 点双精度批查。GPU 加速最显著的地方是连续取少数目标，保存整份数据集还包含大量 CPU 与文件操作。

### 共享和增量处理

- 8 个真实进程同步读取已准备的百万场景。映射、查询、首次 128 × 128 渲染的合计中位时间 1.830 秒，热态帧中位数 3.11 ms。刚加载时私有字节合计 1,615 MB，渲染后 2,032 MB。旧版相同脚本在加载时合计 5,866 MB，首帧合计中位 6.068 秒。两版结果摘要相同。此处 MB 为十进制，未按进程重复累加共享映射页。
- 100 万行可见与投影双计数，首帧 CPU 渲染 5.483 秒，读取 22.80 ms，整帧 10,399,466 字节，其中 JSON 为 8,705 字节。后续 48 次每次移动一个实例，渲染并写盘 p50 54.65 ms、p95 61.31 ms，读取 p50 22.46 ms。每帧 100 万行都与解析预期一致。旧版首帧 58,288,008 字节、读取 1.443 秒，首个修改帧 13.87 秒。首帧与首次修改的计数摘要在两版间分别相等。
- 另一场景 10 万实例，1,024 × 720，9 通道 CUDA 首交。首次 3.516 秒，60 帧固定视角、60 帧移动视角驻留设备的中位耗时为 2.61、2.69 ms。另测 13 次取回数组 p50 20.72 ms，3 次落盘 p50 96.74 ms。建议优先传句柄，在设备上筛选后取证。

### 任务竞争、背压与完整性

|独立客户端|输入与预算|实测|
|---|---|---|
|16，混合负载|12,288 次提交，10 个 CPU 工作进程、1 个 GPU 工作进程，8,960 MB 调度额度|11,264 次合并，1,024 个唯一任务各执行一次。384 次双精度查询、256 帧 CPU、256 帧 CUDA 首交、128 帧 CUDA Studio。最高同时工作 11 个，场景缓存命中 1,005 次|
|16，独立改动|百万实例共用同一基线，每进程申请 256 个独立任务，共 4,096 个。4 个 CPU 工作进程、1 个 GPU 工作进程，`share_seconds=120`|12 个客户端遇到容量不足，最终共选出 1 次调度，全部接收并完成。2,048 帧 CUDA、1,024 帧 CPU、1,024 个射线任务。4,091 次缓存命中，1,997 次 GPU 顶点更新，逐任务核对 16 个位置，共 65,536 处均相符|

首次混合运行从提交到验证完成 94.96 秒。另用仅依赖标准库的校验器重读 72,619,566 字节成品，检查清单、数值、文件、任务状态和采样记录。独立改动批次的 apply 用时 182.52 秒，连同逐项复查共 203.06 秒。完整核验应计算在预算内。

优化期曾用相同 2,048 个唯一任务分别设置共享调度时间为 0 和 60 秒。达到 1,024 任务上限后两次都有 8 个客户端等待空间，调度进程启动由 3 次减至 1 次，apply 从 52.23 变为 41.99 秒。两次验证摘要同为 `96b4b33cbd380e875583dc66dfb5009f6bdd84aac94d71664e5ed1cb0fb76cf7`。小任务不希望等其他批次收尾时保留默认 0 秒。

### 同负载重跑

冻结包第二次运行相同混合负载，用时 65.00 秒。两次均为 1,024 个唯一任务、1,024 次执行。第二次并行改动的 apply 为 149.94 秒，总计 170.66 秒，调度进程运行 2 次。两个 4,096 任务批次按种子和内容匹配后，3,072 个深度数组、3,072 个对象数组、3,072 张压缩标签表和 1,024 组双层射线结果严格相等。对照数据共 8,023,747,735 字节。两次运行的等待时间有差异，不能将一次更快的读数解释为版本提速。

混合负载另外检查了路径追踪的可重复性。每批含 384 组射线、512 张工程图、128 张 640 × 400 的 24 spp GPU Studio 图、384 份压缩标签。

- 默认每次合计 8 个样本、共 3 个采样批次。两次重跑的射线、工程图和标签相等。Studio 中 31 张 PNG 有差异。解码后，32,768,000 个像素中 34 个各有 1 个通道相差 1 个色阶。检查脚本默认将这些差异报告为失败。可显式传入 `--studio-atol 1`，只允许该后端的显示 RGB 有 1 个色阶的差异。
- 需要同一硬件和构建下严格复演时，使用 `ordered_samples=true`。重跑两批各 12,288 次提交，固定为 24 次单样本累计，每 8 批保存。用时分别为 80.92 秒、70.11 秒。完整比较 1,024 个任务的上述成品，70,189,204 字节严格相等。两种采样方案的随机序列不同，应在各自方案内对照。

### 多个独立姿态共享标签

归档内的 `pose_batches.py` 只用标准库，源码位于 `examples/pose_batches.py`。用 `python -I -B -S pose_batches.py` 从 stdin 读入一条 apply_many 或 submit_many 控制消息。可在顶层加 `group_size` 和 `reset`。输出 `status=ok` 时将 `control` 发到同一队列。`positions[i]` 中的第一个值是第 i 个原请求对应的回复 jobs 下标，第二个值是批内帧号，值为 null 时读取作业根目录。只消费已校验的 done 成品，保留整批文件。

~~~python
from examples.pose_batches import compile_message

def make_control(scene_handle):
    common = dict(scene=scene_handle, device="auto", outputs=["object","depth"],
                  size=[320,240], memory_mb=1024, timeout=120)
    return compile_message(dict(
        op="apply_many", agent="line-7", group_size=64,
        reset={"carrier":{"translate":[0,0,0]}},
        requests=[dict(common, patch={"carrier":{"translate":[x,0,0]}})
                  for x in range(20)] + [common],
    ))
~~~

- 只合并同一不可变场景的相邻 solid 请求，允许不同相机、种子和 translate 或 matrix 补丁。每帧的改动均相对于原始场景。上例最后一帧回到原位。reset 由调用者提供，必须与原始场景对应。缺少必要的复位值时拆分。跨场景不能共用一份 reset 表。
- 每组只对应一次取消、超时和重试。保留独立幂等键、优先级或不同取消边界时继续独立提交。大批次受队列总字节数、资源预算和作业超时约束。最多每组 512 帧，规划后不超过 256 个作业。
- 72 个带父子关系、平移和仿射旋转的独立状态按 12 帧一组测试。给出复位表时规划为 6 组，未给时分成 47 个作业。CPU 与 CUDA 各对照自己的独立渲染参考，标签、对象、深度、法线、RGB 和 PNG 都相等。
- 同一百万场景的 4,096 个请求按 64 帧一组，1,024 个查询保持独立，3,072 帧合并为 48 个队列作业。标签数据从 7,344,024,576 字节降至 114,750,384 字节，减少 98.44%。该值只统计 objects.bin。默认保留逐帧恢复，apply 161.78 秒，总计 168.46 秒。逐帧数组与首个命中记录的总摘要同独立版本一致。对更重的作业建议优先保留帧级恢复，短任务也可显式传 `resume_frames=false`，接管时最多重算一整组。
- 两次独立渲染的成品目录各约 8,057 MB，默认合并的成品约 807 MB，另有 3.92 MB 帧级收据。使用 `--replay-group` 的示例仍通过同样的 65,536 处检查，总计 92.12 秒，含 apply 85.66 秒。按文件长度统计，不含队列数据库、共享场景库、目录开销及未发布的暂存数据。三种方式只改变作业边界和恢复策略。

## 中断与恢复

- 安装和强制修复各在只提取 1 个文件时杀掉测试安装器。首次可重试，第二次保留原有就绪记录。再次修复后所有 1,256 个文件通过校验，旧的不可变启动目录仍可调用。崩溃产生的未引用目录可能占用磁盘。
- 16 个进程等待同一条百万实例、512 × 320、512 帧的 CUDA 时间线。两次分别在 64、192 帧时终止独立的调度进程，旧工作进程在 202、234 ms 后退出。期间故意损坏一条帧收据，校验失败的帧重新计算。第三次运行恢复 192 帧、补算 320 帧。总计 81.31 秒，最终只发布一次，逐帧检查对象编号和深度，最大误差 7.11 × 10⁻¹⁵ mm，另跨恢复边界重放 5 个选点。
- 上述批次的完整清单 466,195 字节，顶层回复 342 字节。共享标签 2,398,175 字节，增量快照共 64,360 字节。保留整个批次目录和源场景库，单独搬走一帧可能无法回查。
- CUDA Studio 1,024 × 672、48 spp、4 个图块。在采样中途终止调度进程，工作进程退出用时约 47 ms。重启至验证 8.00 秒，复用 6 个图块采样批次，补算 186 个。固定设备和采样顺序下，与独立全算的线性数组及显示颜色完全相等。同一测试用 Windows Job 对 256 MB 限额的子进程申请 384 MB，申请被拒绝。
- 直接批次写入中断时，pick、compare 与快照读取均拒绝未完成批次。重试缩短批次后，旧索引或旧类型的快照也不可读。持久队列在领取后、进入 publishing 后、目录改名后的独立退出测试均只发布一次。以上均为进程级故障，未模拟主机突然掉电或介质失效。

## 几何回查与展示

- 在独立输出目录中通过只读 OS Mech 主线的公开 CLI 重建并校验带孔板、压圈、壳体、滑台与换姿。紧凑 CUDA 帧取像素 (325, 221)，CPU 回到三角形 843、面 9，原始机械选点回查到半径 11 mm 的真实孔壁，网格与 CAD 回查差约 0.020891 mm。滑台换姿后旧观察包返回 `stale_observation`。另一个固定视角增量测试复用 640 个对象，210 个像素变化。
- 独立读取 19 份中立观察包，19 份 CPU 重放一致，CUDA 和 CPU 逐点比对 1,313,280 个对象 ID，无差异。95 个像素查询返回 90 个唯一解和 5 个歧义。原始索引含未命中与重叠对照，10 个查询得到 7 命中、1 未命中、2 歧义。
- 双高斯真实路径包选点 (101, 383) 对应第 26 号线段。另对合成 100 万线段核验 18,252,897 个采样，CPU 3.195 秒、CUDA 2.236 秒，路径证据一致、RGB 变化像素为 0，线性最大误差 1.33 × 10⁻¹⁵。
- 机械镜筒与透镜展示场景在单卡输出 3,840 × 2,160、512 spp。16 个 960 × 540 图块、每块 64 个采样批次、每 8 批保存，OptiX 降噪 12 块。实际渲染调用 33.38 秒。采样到整卡显存峰值 1,729 MiB、增量 620 MiB，短暂峰值可能漏采。展示场景的地板、光照、平滑和透射用于呈现效果。正式尺寸和光学传播应回到各自上游引擎。

## 隔离验收与迭代

独立客户端只读协议、能力发现和分发包，自行建场景和计算预期。冻结包复演原始 64 项，再增加 19 项中断相关断言，83 项全部通过。

- 未知分拣夹具 191 个节点、159 个渲染实例。移动滑台后，像素选点命中深度 113.5 mm，旧位置露出底板。另一个 2,048 格阵列加遮挡板测试逐行核对 22 份可见性表，共 45,122 行。
- 124 条 JSONL 中 112 个正常请求全部成功，12 个预期拒绝均按协议返回。其中 6 个主动输入错误各用 1 轮修正，另有 1 次取消和 5 次受保护读取。实测请求 61,758 字节、回复 107,594 字节，分段运行计时合计 36.905 秒，单进程工作集峰值 475.70 MiB。5 份文档完整文件共 54,551 字节。未换算模型 token，未将外部数组和图片计为回复。
- 独立终止正在执行任务的调度进程后，备用客户端通过 drive 接管，历史记录含 BROKER_LOST、attempt 为 2，仅发布一次。24 帧恢复 6 帧、重算 18 帧，逐帧掩码和深度正确。
- 隔离审核发现过多项边界问题。现在校验 broker 参数早于任务注册，默认共享时间为 0 时最后一个目标完成后停止新派发，批次覆盖有独立标志，换工作目录后依据原绝对位置复核，旧帧和未完成帧不可混读。修复后重测了 129 条以上请求、跨分块运动、破损记录和直接读取边界。

## 运行边界

- 持久队列基于单机本地文件系统和 SQLite，适用于互相信任的进程。队列容量 1,024 个活动任务，单批最多 256 个。不同队列不会仲裁整机资源。常驻工作进程只在自身上下文保留 GPU 数据。跨进程使用相同的不可变磁盘文件、内存映射和已验证成品。
- 实测一张 NVIDIA 卡。多卡绑定及可见性掩码有逻辑测试。未测多张物理卡、跨主机队列、网络文件系统和驱动重置。显存和调度预算是估计，工作进程内存硬限额需单独开启。等待超时与作业执行超时分开。
- CUDA 首交通道适用于不透明、无贴图、未剖切的实体。需要完整交点、多层、剖切封口、精确可见率时使用 CPU。完整分割、几何回查与展示图的滤波结果分开。安装 Linux Studio 需满足系统动态库依赖，包括 `libatomic.so.1`。本机无网 Linux 环境缺该库，8 个 wheel 校验通过，Studio 实际渲染未通过初始化。`provision.py` 会在自动模式返回 `distribution.fallback` 并选择 CPU 核心。显式 `--profile studio` 或 `--device cuda` 返回 `SYSTEM_LIBRARY_MISSING`。直接运行平铺目录的 bootstrap 时应预先选择可用的配置。

## 单元测试和平台覆盖

Windows 的独立 Studio venv 直接运行已安装 wheel，154 项全部通过，109.620 秒，真实 CUDA 测试开启。测试前核对 36 个引擎模块与 wheel 逐字节相同。独立黑盒用例另计。

Linux 为本机 QEMU TCG 模拟的 x86_64、Ubuntu 内核 6.8、glibc 2.39、CPython 3.12.3，无网卡、图形设备、宿主卷或共享磁盘。两次独立核心来宾共 147 项，136 项通过、11 项跳过。另一次 4 核来宾在上述系统库缺失的环境中，通过本地清单、安装器和核心 ZIP 验证自动回退、首次安装、复用、严格设备拒绝及 CLI。补测之前略过的并发预处理、客户端竞争、设备绑定逻辑和图块规划，4 项通过、3 项依赖 Studio 跳过。3 次合计覆盖同一套 154 项，140 项通过、14 项跳过。模拟环境的耗时不用于主机性能比较。

## 复跑

以下命令从源码仓库或源码包根目录运行，使用安装了本版依赖的独立 CPython 3.12 环境。需要验证指定 wheel 时，从该安装环境运行，把 examples 和 tests 单独复制到空目录，保证 `os_render.__file__` 位于被测安装。Windows 启用 GPU 测试前将环境变量 `OS_RENDER_GPU_TEST` 和 `OS_RENDER_TEST_CUDA` 设为 `1`。不使用 `-O`。每次为输出选择新的专用目录，先跑 mega 再复用。故障脚本只终止脚本自身创建的进程，安装修复脚本会损坏自身刚创建的临时副本。大型测试会生成较多数据，避免在业务队列运行。

~~~text
python -m unittest discover -s tests -v
python -m examples.megascene run/mega --frames 1024
python -m examples.megascene run/cpu --reuse run/mega --frames 100 --device cpu
python -m examples.pose_pressure run/pose --reuse run/mega --moves 180
python -m examples.readers run/readers --reuse run/mega --readers 8
python -m examples.visibility run/vis run/mega --moves 48
python -m examples.large_recovery run/lost --reuse run/mega --followers 16 --frames 512
python -m examples.branches run/fork --reuse run/mega --side 1000 --clients 16 --workers 4 --jobs 4096 --cooperate --share-seconds 120
python -m examples.branches run/grouped --reuse run/mega --side 1000 --clients 16 --workers 4 --jobs 4096 --cooperate --share-seconds 120 --group-size 64 --reference run/fork
python -I -B -S examples/compare_batch.py run/fork run/grouped run/grouped.json --grouped
python -m examples.branches run/replay --reuse run/mega --side 1000 --clients 16 --workers 4 --jobs 4096 --cooperate --share-seconds 120 --group-size 64 --replay-group --reference run/fork
python -I -B -S examples/compare_batch.py run/grouped run/replay run/replay.json --grouped
python -m examples.parallel run/mixed --gpu --clients 16 --workers 10 --each 64 --copies 12
python -I -B -S examples/check_batch.py run/mixed --jobs 1024 --gpu
python -m examples.parallel run/strict-a --gpu --clients 16 --workers 10 --each 64 --copies 12 --ordered-studio
python -m examples.parallel run/strict-b --gpu --clients 16 --workers 10 --each 64 --copies 12 --ordered-studio
python -I -B -S examples/compare_batch.py run/strict-a run/strict-b run/strict.json
python -m examples.check_poses run/pose-cpu --device cpu
python -m examples.check_poses run/pose-cuda --device cuda
python -m examples.fault_recovery run/fault --device cuda
python -m examples.device_bench run/device parts 100000 --size 1024 720 --frames 120 --all-channels
python -m examples.path_compare --out run/paths --segments 1000000
python -m examples.optical examples/optical_scene.json run/optic
python -m examples.stage run/optic/product.json run/stage.json
python -m examples.ultra run/stage.json run/photo --spp 512 --tile 960 540 --vram 2048 --smooth-angle 25 --denoise --checkpoint-every 8
~~~

将 BUNDLE 替换为解压的本平台 Studio 轮包目录，PORTABLE 为解压的 Windows 免安装包目录，RELEASE 为含完整归档集合和清单的目录。分发检查在 Windows 使用 CUDA。机械输入可另外提供，OBSERVATIONS 是包含 index.json 的解压目录，ARCHIVE 是原始观察 ZIP，MECH_MAIN 是只读的 Windows 机械主线并带有自己的可用 CLI。后两项 CAD 测试在固定相对目录 out 下写入，使用单独的工作目录。

~~~text
python -I -B -S examples/install_stress.py BUNDLE run/installation --clients 12
python -I -B -S examples/install_recovery.py BUNDLE run/interrupted
python -I -B -S examples/cross_install.py BUNDLE run/mega run/cross --portable PORTABLE
python -I -B -S examples/distribution.py RELEASE run/distribution --cuda
python -m examples.observations OBSERVATIONS --out run/observations --device cuda
python -m examples.path_fixture ARCHIVE --out run/double-gauss
python -m examples.flight MECH_MAIN
python -m examples.compact MECH_MAIN
~~~

分发工具从已构建 wheel 及锁定的本地文件组装归档。`portable.py` 需要本机现有的官方 CPython 3.12.6 嵌入式 ZIP 和全量 Windows 轮包。`release_files.py --git GIT_EXE` 以本仓库 Git 跟踪文件形成源码包，核对两个平台的 wheel、引擎源码、免安装内容和文档。可附加 `--evidence FILE` 纳入与该构建匹配的测试汇总。清单和证据不属于引擎运行依赖。
