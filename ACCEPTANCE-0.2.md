# OS Render 0.2 本地验收

> 此页为历史记录。最新复测与限制见 [0.3 验收](ACCEPTANCE-0.3.md)。


Windows 11 x64，CPython 3.12.6，32 逻辑处理器，GeForce RTX 4060 Laptop GPU 8188 MiB。Mitsuba 3.10.0，Dr.Jit 1.6.0。代码分支 agent/codex/render。所有成品和测试数据留在 dist、out，不提交二进制或发布包。

## 交付物

- dist/os-render-0.2.0-win64.zip 为完整 Windows 免安装版，约 86.1 MB，含独立解释器。解压后用 os-render.cmd doctor --device cuda。也可直接用 python.exe -B -m os_render pool。
- dist/os-render-0.2.0-windows-x64-offline.zip、dist/os-render-0.2.0-linux-x64-offline.zip 为 Python 3.12 离线依赖集合，分别约 75.1 和 97.1 MB。bootstrap.py --env 必须指向专用环境。Linux 只验证文件、wheel 平台标记和锁文件摘要，未运行，缺少 WSL 与容器运行时。
- dist/os_render-0.2.0-py3-none-any.whl 仅包含本项目包，外部依赖需单独安装。dist/SHA256SUMS 含四项摘要。三个 ZIP 已用 testzip 全文件检查。
- 开箱回归 out/portable-tests.log 27/27，含真实 CUDA。out/portable-doctor.json 四项真实渲染检查均通过。LLVM 初始化在本机 stderr 有警告，scalar_rgb 和 cuda_ad_rgb 可正常工作。离线 bootstrap --repair 后 pip check 成功，out/offline-test.log 26 项通过、1 项 GPU 跳过。
- 复测时使用独立目录。CPU 与 GPU 共享几何和相机。GPU 采用硬件首交查询，无光栅后端承诺。重新使用同一场景和相机时保留最近的 Studio 编译结果，采样仍实际执行。GPU 首交缓存单份合并几何，变化时重建。CPU 复用未变投影片段。内存映射是只读的本地文件共享。

## 对照实测

out/bench/bench.json 记录每次请求、文件字节及多进程调度结果。预先加载模型，每组去掉第一次，取其余墙钟中位数，含编码和写盘。Studio 产品图使用 6 线程 CPU 设置，precision 灯光和种子 42。短样本不作稳定吞吐承诺。

| 场景与请求 | CPU 秒 | CUDA 秒 | 热样本数 CPU / GPU |
|---|---:|---:|---:|
| 480×300 镜筒，8 spp，只要 RGB | 0.1989 | 0.0922 | 4 / 4 |
| 同上，全通道含各层命中 | 0.5654 | 0.4489 | 2 / 2 |
| 1280×800 镜筒，32 spp，4 批，只要 RGB | 5.0613 | 0.3272 | 2 / 3 |
| 800×520 孔板，工程 RGB | 0.1084 | 0.0822 | 6 / 6 |
| 同孔板，RGB、对象、深度、法线、三角号与权重 | 0.1455 | 0.1726 | 4 / 4 |

第一次 CUDA Studio 调用 3.364 秒。小图全通道 66583688 字节，只要 RGB 为 139505 字节，减少 99.79%。多通道工程图受主机还原和写盘影响，auto 对小模型的几何通道优先 CPU。孔板 130728 个共同前景像素，对象、三角形不一致数均为 0，最大深度差 0.000051497 mm。GPU 浮点化、边界和共面仍可能改变首交，须以原始包和 CAD 回查为准。

混合作业池同时提交 1 个 CUDA 和 2 个 CPU 产品图作业，三进程 PID 不同，冷批 4.219 秒，复用会话后 0.264 秒。另见 JOBS.md 的双 CPU 实测。首帧初始化独立计入。多进程超时、取消、进程被终止、后续新任务恢复及冲突拒绝均有回归。

out/cuda-product/rgb.png 为 1600×1000、256 spp、32 批、3500 MB 预算的产品图，帧计时 5.130 秒，未计调用前的输入读取和编译中立几何。out/compact-cad/verification.json 来自免安装包，CUDA 只写 RGB 和帧元数据，随后对 (325,221) 以 CPU 单射线回查三角 843、面 9，OS Mech 精确投影距离 0.02089147 mm。未混用 GPU 权重与 CAD 计量。

## 自主观察与盲测

- out/autoview/observe.json 在双透镜展示装配上检查 housing/aperture。16 个自然视角与 16 个剖切候选中选择 3 个，目标 4096 个面积样本的估计覆盖为 64.09%。三幅图的目标投影可见比例分别为 100%、100%、98.14%。这两个指标分母不同。遮挡判定忽略透明透射，按最近几何表面。镜筒和光阑是示意件。
- 隔离 Agent 仅看文档和能力发现，在新环境离线安装，用独立模型同时检查封闭罩内圆柱和球体数据集。两个 CPU 槽分别执行，含启动 1.687 秒。3 个剖面估计覆盖 72.95%，5 帧实例掩码逐像素核对通过。有效任务 3/3，零向量输入按预期失败，同一会话修复后首交 6.5 mm。原始记录 out/acceptv2/log.jsonl，针对集成候选包，最终包另行复测。
- 独立源码审查发现精简帧身份校验不完整、时间线文件冲突漏检、剖切沿用已剔除表面的歧义。先在 out/review.log 复现三个失败，再修复并固定为回归。测试分支已全部合入任务工作树。

## 复算

以下命令在源码根目录执行。用 README 的方式先创建带 studio 的环境，完整重跑需 Windows、可用 CUDA 与 OS Mech 公开主线的 CLI。只跑核心不需要它们。已有 out/flight.json 和光学场景时可跳过旧版飞行案例。

~~~powershell
$env:OS_RENDER_GPU_TEST='1'
.venv/Scripts/python -m unittest discover -s tests -v
.venv/Scripts/python -m examples.optical examples/optical_scene.json out
.venv/Scripts/python -m examples.flight ../../os-mech/main
.venv/Scripts/python -m examples.bench
.venv/Scripts/python -m examples.compact ../../os-mech/main
~~~

构建使用 uv build --wheel，随后 python bundle.py win dist/windows-x64 和 python bundle.py linux dist/linux-x64。依赖 URL 和 SHA-256 来自 uv.lock。Windows 免安装包另需 Python 官方 python-3.12.6-embed-amd64.zip，调用 python portable.py out/python312-embed.zip dist/windows-x64 dist/os-render-0.2.0-win64，输出目录必须不存在。portable.py 校验本次使用的解释器压缩包摘要。构建机用 CPython 3.12 x64 和 pip。离线集合 ZIP 在打包目录根部包含 bundle.json、bootstrap.py 及所有 wheel。

## 未覆盖的边界

- 运行池是单个本地父进程控制的 JSONL 或 Python API。多个独立客户端需共用同一调度方。没有系统级守护进程、持久作业队列、自动重放、跨池锁、相同请求自动合并或多机调度。任一工作进程被硬终止会丢失其全部命名会话，需上游重放。静态文件引用需保持不变。
- 时间限制可由池硬终止进程。CPU 内存和显存是预估与入队控制，未做操作系统硬隔离，GPU 自动降低每批样本数，不做自动分块。只验证单 NVIDIA 设备，未实现 Vulkan、其他厂商 GPU 和多卡。没有长期压力测试。小规模测量不能外推到百万三角、百万光线或多用户高并发。
- 工程全层、透明、剖切、精确选点仍走 CPU。只支持显式 NPY 文件映射，未接入 GPU Tensor 或跨进程共享 BVH。自动观测使用有限候选和启发式评分，没有保证全局最优。数据集支持可见实例、类别、相机及几何通道，没有光流、完整遮挡掩码或真实传感器噪声模型。
