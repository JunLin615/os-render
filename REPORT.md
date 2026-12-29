# OS Render 技术方案与飞行记录

> 此页为历史记录。最新复测与限制见 [0.3.3 验收](ACCEPTANCE-0.3.3.md)。


2026-12-28，Windows x64，CPython 3.12.6。独立本地开发分支 agent/codex/render，MIT。以下单次墙钟测量不作为性能保证。

## 决策与协议

1. Python、一次性 CLI、常驻 JSONL 共用 Session。场景加载时适配为右手 mm 世界，显式保留来源，稳定对象名与帧内紧凑整数分离。贴图和科学标量不改顶点。机械观察包直接用世界顶点，永不再套 frame。相机、设置、修订及来源在 frame.json，数据在无 pickle NPZ。几何变更后用锁定相机重算。批量传入参数而非重复传网格。
2. 选型小样先在 256 方形区域投影球网格，NumPy 计算 219372 个候选、65403 个三角内点约 20.6 ms，仅计包围框及权重，初次直接逆矩阵遇到侧向退化面，正式实现跳过投影零面积。离线对照为 Mitsuba 3.10 的 256×192 球、8 spp、种子 42，冷启动含导入约 0.480 s，热帧 0.0239 s，场景和口径不同。另见 STUDIO.md。两路分别优化精确索引与光传输，保留 CPU 离线能力。未比较专用 C++ 光栅器或其他 GPU 内核。
3. 工程路径在投影包围框内每批最多 131072 个候选，用 float64 屏幕重心和倒深度修正，按像素、深度、实例与三角排序。保存原始层，封口按剖面前交点奇偶性推定。缓存几何及每实例投影片段，按源对象、世界矩阵、相机和尺寸失效。相机变化全部重投，按帧重新排序和着色。展示路径按目标重心平移及缩放后交给 Mitsuba，展示经曝光、ACES 近似曲线和 sRGB 编码。机器 ID 始终独立。多样本展示的选点保守返回歧义。
4. NumPy BSD、Pillow HPND、trimesh MIT、manifold3d Apache-2.0（示例布尔运算），安装目录合计约 66.9 MB，含 numpy.libs 和部分缓存。可选 Mitsuba 与 Dr.Jit 为 BSD 类许可，额外约 147 MB。分发时需保留各依赖及捆绑组件许可。未捆绑二进制依赖。Windows 已验，Linux 配置无 DISPLAY 的轻量 CI，当前机器无 WSL 和容器工具，未实际执行。未验 macOS、其他 Python 与 CUDA。

## 从工作树复测

从仓库根目录运行以下 PowerShell 命令。前三行完成安装、回归和能力探测。OS Optics 示例使用随库导出。运行机械回查前，将环境变量 OS_MECH_ROOT 设为已安装自身 CLI 的 OS Mech 主线目录。生成文件保存在 out。

~~~powershell
uv sync --frozen --python 3.12 --extra studio
.venv/Scripts/python -m unittest discover -s tests -v
.venv/Scripts/os-render capabilities
.venv/Scripts/python -m examples.optical examples/optical_scene.json out
.venv/Scripts/python -m examples.flight "$env:OS_MECH_ROOT"
.venv/Scripts/python -m examples.motion
.venv/Scripts/python -m examples.blind
~~~

## 验收证据

- dist 下 wheel 在独立 out/clean 环境仅装核心依赖，python -I 运行 10/10 通过。覆盖 6×4 mm 正交投影 2400 像素、深度 9、+Z 法线、透视往返、可见性、透明与同深度歧义、隐藏、封口、1e8 mm 偏置下 0.001 mm 细节、增量、局部重算、预算、焦点和失败回滚。OBJ、STL、PLY、GLB 单盒读入冒烟通过。Ruff F/E9 通过，未做全风格清零。
- out/flight.json 为逐项记录，packet 字段指向原包。OS Mech 63a9eec，plate/rgb.png 为 800×520，0.942 s。像素 (325,221) 的面 9、三角 843 原样回查，CAD 返回 projected，半径 11 mm，网格与 CAD 相距 0.02089147 mm。slider 与 moved 的 slide=10、15 均回查成功，0.255/0.179 s，用 10 的包查 15 得 stale_observation。ring 和 shell 为布尔生成的开槽压圈及异形壳，24 spp，0.885/1.143 s，未对这两件做 CAD 计量。
- section 1440×800，80 个对象，3.337 s。product 1280×800，41 个对象，96 spp、3 批、6 线程、种子 42，33.690 s，约 2.92 百万相机样本/秒。均含机器缓冲和文件写入，不含场景加载与几何编译。LLVM 初始化警告不影响 scalar_rgb。光学依据及展示光阑限制见 OPTICS.md。spindle.gif 为 36 帧，out/motion 下有逐帧姿态。
- array 为 640 个共享几何的部件，800×500，0.417 s。只改 part302 材质，changed 复用 640 份投影片段，0.278 s，changed/diff.png 仅 210 像素，半开框 [360,254,375,268]。几何移动另由核心测试验证，两个对象保留一个缓存，200 像素变化。
- 隔离 Agent 在只读文档及能力发现后独立构造导轨与随动传感器。6/6 目标完成，8 次请求，故意错 ID 和圆柱三角边界各修复一轮。移动 40 mm 后世界 X 从 −17.833 到 22.167，旧位置露出轨道，差异 9360 像素。启动到比较 0.470 s，首帧 0.372 s，重绘 0.042 s，Python 峰值工作集 76.25 MiB，另两启动进程 7.30 和 6.45 MiB，非同步总峰值。盲测当时文档和能力 8995 字节，请求 1226、响应 3271 字节，不含工具包装与试跑，未计模型 token。原记录 out/blind/log.json、result.txt。独立审核后已修复斜视相机末位误差、错误请求污染会话、特写眼距不足，加入回归。单次盲测不代表总体成功率。

## 尚存限制

中心采样可能漏亚像素细线，精确共面或擦边不能作 CAD 判据。只支持单平面工程裁切，封口需闭合、无自交、视线从裁去侧进入。线框显示三角边，不生成 CAD 矢量隐线。自动选视角仅七向可见面积启发式。热图、纹理限工程路径，曲线为折线管，未专门拟合光束包络。光学限指定平凸子集。无原生关节求解。无自适应降噪或跨帧路径追踪加速结构复用。内存为预估与片段数量检查，不能限制外部库或单个超大网格峰值，超时是协作式。崩溃需调用方重启和加载快照，未提供守护进程、自动续算或硬资源隔离。大场景全层 NPZ 占用较高，尚未实测百万实例。
