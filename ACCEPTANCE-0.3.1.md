# OS Render 0.3.1 本地验证基线

这份记录保留 Windows 临时目录兼容性修复后、Studio 跨视角网格复用前的结果。测试使用独立安装的 wheel。发行工具和标准库客户端随源码独立演进，最终交付件的确切身份以其 `artifacts.json`、`verification.json` 和 `verification-archives.json` 为准。

- 引擎 wheel 的 SHA-256 为 `0dc3436a87f6d40cf1369ed5dbc28714cf222bcfc43c13ff2257cda79cf6e70c`。两次离线构建一致。Windows 11、CPython 3.12.6、32 个逻辑处理器、RTX 4060 Laptop 8188 MiB、驱动 616.87，OpenBLAS 每进程 1 线程。时间含同机并发负载和文件校验，不能外推硬件上限。
- 真实 CUDA 和中文临时路径下，Windows 安装版 161 项通过。无网络、无显示 Linux x64 来宾执行同一套 161 项，146 项通过，15 项因 GPU、可选 Studio 或 Windows 语义跳过。使用 Ubuntu 6.8 内核、glibc 2.39、CPython 3.12.3、QEMU 4 核及 4096 MiB。来宾缺少 libatomic.so.1，未验收 Linux Studio 或 Linux CUDA。
- 回放 0.3.0 独立验收套件，仅调整客户端、回放器的安装路径、版本和摘要。64 个主断言及 19 个补充断言通过。127 条消息中含 12 次预期拒绝。这一轮没有重新开展盲测。首次独立验收的范围与复算命令见 [0.3.0 记录](ACCEPTANCE-0.3.md)。

## 启动与恢复

0.3.0 在 Windows 中文 TMP 下导入 Dr.Jit 1.6 时可触发进程异常退出。0.3.1 在首次导入前查找同目录的可用短路径，或采用已配置的替代临时目录。仅初始化期间调整本进程 TMP，退出时恢复。无法安全选择时返回 `NATIVE_TEMP_PATH`。不修改系统设置或驱动。新安装先保留候选记录，通过全部文件核验和实机探针后才提交就绪记录。

- 12 个 CPU 客户端同时首装，1 个创建、11 个复用。实际中止首次解包和后续修复，原命令继续可用。损坏模块会触发修复。
- Windows Studio 预验收包共核对 2140 个已安装文件。解包完成而探针未通过时强制终止，再启动仍可校验并复用同一候选目录。损坏候选被拒。三个并发探针失败未修改原就绪记录。自动策略可回退到独立核心环境。
- 512 帧、百万实例和 16 个等待客户端，在第 64 及 192 帧中止调度进程并破坏检查点。三次尝试只发布一次，复用 192 帧，重算 320 帧。逐帧深度最大误差约 7.11 × 10⁻¹⁵ mm。
- 1024 × 672 有序采样在 GPU 工作进程丢失后复用 6 个分块采样轮，补算 186 个，和完整对照逐通道相同。测试覆盖本机进程崩溃，未模拟断电或多机存储故障。

## 进程与队列

32 个独立进程通过屏障同时起跑。每个进程提交同一组 1024 个任务，起点轮转。10 个 CPU 工作进程、1 个 GPU 工作进程。每轮含 384 组双精度查询、256 份 CPU 图、256 份 CUDA 首交图和 128 份 CUDA Studio 成品。三轮 32768 次提交均去重 31744 次，每个任务仅执行一次。

|每次 submit_many 请求数|提交调用数|全部提交完成|单进程提交 p50 / p95|全部结果已校验|
|---|---:|---:|---:|---:|
|32，首轮|1024|19.29 s|12.38 / 17.38 s|79.65 s|
|256|128|8.26 s|3.51 / 5.96 s|72.46 s|
|32，回测|1024|20.57 s|11.92 / 18.24 s|99.84 s|

每批大至 256 个短请求可减少队列写事务。单批仍有 16 MiB 上限，长尾延迟和主动取消敏感的作业应使用较小批次。另测 16 进程共 12288 次提交。所有批次按任务内容配对，严格采样的图像、标签和射线共 70189204 字节完全一致。批量与主机负载会影响耗时。

## 场景与图像

- 一百万实例、展开 1200 万三角形。CUDA 1024 个视角扫描 p50 / p95 为 3.95 / 7.05 ms，4096 个几何回查通过。CPU 100 个视角为 170.27 / 202.36 ms。8 个映射进程加载后私有内存总计 1614.5 MB。连续 180 次移动单件，更新 46 个分区中的 1 个，含初态的 181 次验证均一致。
- 16000 × 16000 正交视图逐像素验证 2.56 亿个像素。16 个客户端 148 次提交，16 组作业，注入一次故障后共 17 次执行。另以 16 个进程核对 1048576 个随机采样点。CPU 与 GPU 上 72 个姿态各核对了直接执行和分组执行的通道、标签及回查。
- OS Mech 观察包提交 `680ba46` 的 19 个输入全部命中映射缓存，1313280 个像素中 GPU 实例 ID 与 CPU 无差异。只读主线 `47078b5` 的孔壁预览回查到三角形 843、面 9，网格与 CAD 投影点相距 0.02089147 mm。滑台换姿后返回 `stale_observation`。该距离不能代替 CAD 计量。
- 100 万段科学路径，18252897 个采样点。CPU 3.58 s，CUDA 2.48 s，RGB 无变化，证据相同。4320 × 2400 光机工程剖面与基准对照 1152000 个采样中心，RGB 无变化，保留 6 个歧义中心。
- 3840 × 2160 产品图使用 512 spp、16 个分块、OptiX 降噪，耗时 38.48 s。120 帧、1152 × 648、96 spp 环绕轨迹首次 89.57 s，再次复用只读成品 0.21 s。两者均使用展示灯光。光路与光学结论由上游引擎提供。
- 对相同轨迹设置单通道差上限 128。试跑中 1200 万样本上限的最大差 138，600 万为 105。后者通过试跑，但 120 帧完整复核发现 12 帧超限，峰值 156，最终选回基准。独立整图读数与客户端分块复核一致。再次执行无需调度工作进程。故完整质量门槛应使用 [qualify](PROFILE.md)。

## 复算增量

使用与本版匹配的独立安装，将输出放入专用空目录。涉及故障注入的命令仅针对其自己创建的进程和目录。大场景构建、独立读图及归档安装方式另见 [前一版](ACCEPTANCE-0.3.md)、[大图](TILED.md) 和 [选参](PROFILE.md)。

~~~text
python -m examples.parallel run/b32 --burst --clients 32 --workers 10 --each 32 --copies 32 --gpu --ordered-studio --submit-size 32
python -m examples.parallel run/b256 --burst --clients 32 --workers 10 --each 32 --copies 32 --gpu --ordered-studio --submit-size 256
python -I -B -S examples/check_batch.py run/b256 --jobs 1024 --gpu
python -I -B -S examples/compare_batch.py run/b32 run/b256 run/compare.json
python -I -B -S examples/native_install.py RELEASE run/restart --cuda
python -I -B examples/check_profile.py --clients 12 --cuda run/profile
python -m examples.orbit run/stage.json run/orbit
python -I -B examples/check_qualification.py run/orbit run/quality --max-total-samples 18937110528 --max-delta 128 --min-saving 0.05
~~~
