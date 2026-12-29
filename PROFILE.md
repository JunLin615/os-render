# CUDA Studio 采样批量选择与整批复核

`studio_profile.py` 是 OS Render 0.3 系列的可选客户端。用途为在同一台 NVIDIA 主机上，为大量相机视图选择 `max_batch_samples`。仅适用于展示 RGB。物体 ID、深度、机械计量和光学传播继续使用各自的工程协议。

0.3.2 的单平台 ZIP 也内置脚本和本文。

0.3.2 的 request 可带 [固定布光](STUDIO.md) 参数 `studio_rig`。选参、基准和最终逐帧核对使用同一份灯光设置。省略时灯光随相机移动。切换设置后需重新取基准。

## 从发行清单启动

先从可信来源核对 `artifacts.json` 和所选文件的 SHA-256。按 `kind=studio-profile` 取参数数组。脚本和本文放在发行归档旁边，源码包内对应 `examples/studio_profile.py` 和 `PROFILE.md`。这些文件不需要放进运行时目录。

- `discover` 用标准库即可执行 `capabilities` 和 `plan`，无需设备、引擎、场景文件或可写队列。
- `entry` 用已安装 Studio 的解释器或 Windows 免安装目录的 `python.exe`。`unpack` 则代入 `provision.py` 返回的 `install.command[0]` 和末项 `run.py`。脚本名替换为实际路径。使用参数数组启动，无需 shell。先用引擎的 `doctor --device cuda` 确认两个 CUDA 探针都通过。
- 每次从 stdin 读取一个 UTF-8 JSON 对象，也可在命令末尾追加 JSON 文件名。成功时读取唯一 stdout 行的 `status=ok` 和 `result`。失败返回退出码 2、`code`、`message`、`retryable` 和 `action`。原生后端日志写 stderr。

~~~text
PYTHON -I -B -S studio_profile.py
INSTALLED_PYTHON -I -B studio_profile.py trial.json
PYTHON -I -B -S studio_profile.py --unpacked RUN_PY trial.json
~~~

第一次发送 `{"op":"capabilities"}`，取 `result.example`。可以用以下小请求检查贯通性。它故意包含两种更小的批量，不能用于判断别的场景。

~~~json
{
  "op": "plan",
  "root": "out/profiles",
  "request": {
    "device": "cuda", "mode": "studio", "outputs": ["rgb"],
    "size": [320,200], "spp": 8, "seed": 7,
    "memory_mb": 1024, "vram_mb": 2048,
    "camera": {"view":"iso"},
    "scene": {"objects":[{"id":"part","box":[4,2,1]}]}
  },
  "caps": [128000,256000], "repeats": 2
}
~~~

## 估算、选择、执行

1. `plan` 只计算成本和形状约束，实际的场景与相机校验在执行时完成。`request` 是不带 `out` 的静态 Studio 渲染，可使用内联场景、JSON 路径或不可变场景句柄。显式提供尺寸、采样数、主存和显存额度。`camera` 与 `views` 二选一，后者最多 512 个相机。外层 `views` 为最多 8 个不重复的零起始相机下标，默认均匀抽取最多 3 个。`caps` 最多 7 个额外候选，自动加入原始上限，未指定原始上限时以 4,194,304 为基准。显式指定的原始上限为硬上限。`repeats` 允许 1 到 8。`ordered_samples=true`、`passes=spp` 或只有一个可用上限会跳过试跑。
2. `primary_samples` 计入每个候选、每次重复、每个选中机位的 1 spp 预热和完整采样帧。`production_samples` 为原请求总样本，`pilot_fraction` 是二者之比。默认 `max_samples=2000000000`，超限的 `plan` 给出 `fits=false`，`profile` 拒绝执行。可选的 `max_pilot_fraction` 先限制占比，超出时保留原配置并返回 `skip="over pilot fraction"`、`primary_samples=0` 与原计划的 `proposed_samples`。短任务建议设为 0.1 或直接使用原请求。成本还受编译、反弹、降噪、磁盘和其他进程影响。
3. 把 `op` 改成 `profile`。多个进程共用同一绝对 `root`，分别指定外层 `agent`。可以用 `device_index` 绑定 `devices` 枚举出的物理编号。默认选择首个可见设备。每个设备、驱动和引擎构建组合有独立队列，单个 GPU 工作进程串行复用。先发布场景，再提交不可变任务。`result.queue` 可供队列诊断。保留场景库、队列及 `profiles` 的原始位置。超时或进程被杀后重发同一请求以复用或接手。已到失败终态的作业需检查队列错误并显式重试。更换硬件、驱动或构建后重新运行 `profile`。
4. 每次重复反转候选次序，每对候选使用相同相机和试跑种子。新一轮重复使用不同种子。更换 `trial` 名称会生成另一组试跑，相同试跑只调整质量门槛时可复用现有结果。拒绝无编译缓存、计时无效、恢复了部分采样或实际分块与采样轮数没有变化的提速。显存和批量约束可能把多个候选压到同一个执行计划。`estimate_mb` 为引擎估算，不能代替设备峰值实测。
5. 默认要求配对帧耗时比的中位数至少节省 10%（`min_saving=0.1`），每张图的 8 位 RGB 通道平均绝对差不超过 1（`max_mae`），任一通道峰值差不超过 32（`max_delta`）。比较对象为同一种子的基准图。不同批量改变采样序列，差异不能解释为物理准确性。若无候选满足条件，`changed=false`。选择结果只改变批量上限，保留生产种子、分辨率、采样数、相机、显存与内存预算。
6. 将 `result.profile` 代入 `{"op":"apply","profile":"PROFILE"}`。返回已校验的 `job`、`out`、`publication`、帧数、实际后端及调度方案数。`duplicate=true` 且 `broker_runs=0` 表示调用方复用已有任务且没有担任调度进程。执行前核对选择文件摘要及设备和构建身份。`timeout` 在最外层限制等待，在 `request` 内限制单个任务。运行目录仅供可信本机进程，不用于不可信脚本或跨主机协作。

## 需要全量画质检查时

抽样检查不能约束未试跑的相机。需要逐像素门槛时按 `capabilities.result.audit_steps` 依次提交三条单独请求，复用同一个 `profile`。

~~~jsonl
{"op":"apply","profile":"PROFILE"}
{"op":"apply","profile":"PROFILE","reference":true}
{"op":"audit","profile":"PROFILE"}
~~~

`reference=true` 复算或复用原始生产请求。只有在两个配置不同且均无已存成品时，才需计算两整批。`audit` 本身不会提交渲染。它从两份请求推导出作业编号，验证每份成品，逐帧分段比较解码后的像素。任一帧超过任一门槛时整批返回基准的 `out`，不会混用不同批量的帧。只消费最后一步的 `selected` 与 `out`。`compared=false` 表示保留了原配置，仅有一份任务。缺失或损坏的成品会报错。需要同一构建和硬件下的严格复演时使用 `ordered_samples=true`，保留原始输出和摘要。

## 按总预算自动复核

0.3.1 客户端增加 `qualify`。它一次完成选参、出图、整批核对和最终选择。对同一份请求，先设 `op=plan`，保留 `root`、`request`、选项和 `max_total_samples`。读取 `qualification.action`。确认计划后把 op 改为 `qualify` 即可。成功只消费最外层的 `job`、`selected`、`out` 和 `publication`。即使抽样通过，仍可能有单帧超限，整批会返回基准。

~~~jsonl
{"op":"plan","root":"out/profiles","request":{"scene":{"objects":[{"id":"part","box":[4,2,1]}]},"camera":{"view":"iso"},"mode":"studio","device":"cuda","size":[320,200],"outputs":["rgb"],"memory_mb":1024,"vram_mb":2048,"spp":8,"seed":7},"caps":[128000,256000],"repeats":2,"max_total_samples":4480000,"on_budget":"reference"}
~~~

- 此例最坏情况是试跑 3,456,000 加基准、候选各 512,000，共 4,480,000 个主样本。`qualify_samples_upper_bound` 是调整前的上界。固定采样顺序或无需比较时仅计一次生产。无配置变更时也只提交一次生产。
- 总预算不足或试跑超过 `max_samples` 时默认 `reject`，在建队列、加载场景和探测设备前拒绝。指定 `on_budget=reference` 且能容纳基准时跳过试跑。示例把总预算降为 512,000 即可测试，降为 511,999 则拒绝。对存在缓存的请求也先按冷启动估算。
- `budget.reserved` 是预算决策后的上界，`nominal_samples` 记录本次计划涉及的试跑及整批样本，包括复用的结果。重试和次级光线可能额外消耗资源。队列等待共享 `timeout` 余额，正在收尾的任务和文件复核可能继续耗时。失败可原样重放。按 `pilot` 和 `stages` 内的重复数和调度次数判断复用。
- 目标是有明确质量门槛的场景。为完整对照需保留两套不同配置的图片。只想低开销试跑时使用原有 `profile` 和 `apply`。单次短任务可直接用基准。

## 复算

在源码根目录用 `PYTHON -I -B -S examples/check_profile.py` 运行纯调度检查。使用已安装的 Studio 解释器运行 `INSTALLED_PYTHON -I -B examples/check_profile.py --clients 12 --cuda out/profile-check`，指定新的空路径。该检查并发启动独立客户端，检验场景写入、试跑去重、变更质量阈值后复用、固定顺序、预算跳过、拒绝损坏文件及设备信息不符、生产复用与结果核验。

## 0.3.0 本机验证与失败反例

Windows x64，CPython 3.12.6，RTX 4060 Laptop 8188 MiB，驱动 616.87。0.3.0 的摘要见该版发行目录 `verification.json` 的 `studio_profile`。离线样例包包含 `profile-plan.json` 和 `stage.json`。解压后从该目录调用，先用 `plan`，再改为 `profile`。默认门槛会保留基准。为重现实验，将外层 `max_mae` 改为 1.25，`max_delta` 改为 128，执行选择和上述整批核验。时间和具体差值可能随设备和同时负载变化。

- 无设备测试复核 5,760 个预算组合和 4,096 个选择结果。另用 12 个独立进程同时请求同一轮 CUDA 试跑，96 个提交合并为 8 个唯一任务。生产作业执行一次，其余 11 次复用。更改质量门槛后 8 个试跑结果全部命中。损坏的选择记录和不匹配的驱动信息均被拒绝。
- 镜筒环绕轨迹为 120 个机位，1152 × 648，96 spp，OptiX 降噪。主存预算 3,072 MB，显存预算 3,200 MB。取第 0、39、72 号相机，各重复两轮，4 个上限，24 帧预热与 24 帧测量，共 1,737,842,688 个主样本。基准 4,194,304 对应 20 轮，较大的 12,000,000 对应 6 轮。后者的显存估算从 1,243 MB 增为 2,820 MB。
- 两次在同一组相机与生产种子下测得执行时间分别为 112.13 和 89.46 秒、151.87 和 94.62 秒，各自先基准后候选。上述时间包含新进程启动和队列交付，不含试跑与全量复核。第二组从空队列试跑 48.11 秒，约占生产样本的 20.2%。编译、存盘和系统负载会改变实测收益，单次短任务可能无法抵消试跑成本。
- 第二组试跑峰值差 115，全部画面复算后峰值差 179。整批对照耗时 7.54 秒，15 帧超过 128，返回基准。另一组对照把峰值门槛显式放到 255，复用现有渲染并正确选择候选。独立脚本按整帧数组计算，最大色阶差、最大与平均绝对差、变化像素和帧数均与分段读图一致。同批量的两次轨迹重算也观察到局部差异，默认 GPU Studio 不能保证逐位一致。
