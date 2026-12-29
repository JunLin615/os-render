# 离线路径追踪与复测

只需在使用离线渲染的环境安装 Mitsuba。实测 Windows x64、Python 3.12.6、Mitsuba 3.10.0、Dr.Jit 1.6.0、NumPy 2.5.5。两个渲染依赖的 wheel 元数据均标注 BSD，详见 [Mitsuba](https://github.com/mitsuba-renderer/mitsuba3) 和 [Dr.Jit](https://github.com/mitsuba-renderer/drjit)。本仓库没有打包第三方二进制。安装下载量约 46.3 + 4.3 MiB，两个模块目录文件共 147,351,624 字节，不含 NumPy、Python 与安装元数据。测试机 Dr.Jit 报 LLVM API 初始化失败的 stderr 提示，CPU 的 scalar_rgb 仍正常工作。Linux 和 CUDA 未在此样本验证。

## 0.3.2 连续观察与固定布光

复用同一 Session、serve 进程或驻留工作进程。先 load 场景，再发多次 render 和 patch。也可一次传入 views。默认灯光随相机移动。需要在同一照明下比较不同视角，可传入独立的 `studio_rig`。下例让两台相机共用第一台的灯位。

~~~json
{"op":"render","mode":"studio","device":"auto","scene":{"objects":[{"id":"cover","box":[3,2,1],"material":{"kind":"metal","roughness":0.3}}]},"studio_rig":{"eye":[5,-8,4],"target":[0,0,0],"up":[0,0,1],"span":5},"views":[{"eye":[5,-8,4],"target":[0,0,0],"up":[0,0,1],"span":5},{"eye":[2,-6,7],"target":[0.4,0,0],"up":[0,0,1],"span":4,"perspective":true}],"outputs":["rgb","linear"],"size":[384,256],"spp":8,"out":"work/fixed"}
~~~

`studio_rig` 只接受 eye、target、up 和 span 四个必填字段。前三者是三元向量，位置和正数 span 使用场景长度单位。eye 到 target 的方向与 up 不得平行。target 和 span 决定灯光中心和归一化尺度，eye 决定朝向。固定灯光不改变投影或工程 ID。改变灯光可能改变镜面高光和曝光，跨灯光比较需重新取基准。检查点身份包含该设置。

每帧的 `studio_plan.lighting` 为 camera 或 fixed。读取 `studio_plan.scene_cache` 判断本次工作量。

| 值 | 已复用部分 |
|---|---|
| cold | 首次编译，或后端、归一化空间、平滑角已变 |
| geometry | 所有原生形状可用，重建灯光或积分器等场景状态 |
| partial | 按内容核对后只重建变化的形状组 |
| compiled | 已编译的原生场景仍有效，独立建立相机与成像面 |
| checkpoint | 所有采样进度已恢复，跳过原生场景编译 |

普通表面按每 4096 行和材质分组，同材质的发光表面跨块合并，以保留光源采样语义。`geometry_blocks_scanned` 统计重新读取的行块，`shape_groups_built` 和 `shape_groups_reused` 统计原生形状组。设备上的场景只在同一进程内复用。不同进程可共享只读场景、已准备的映射文件、持久队列结果和检查点。会话关闭、unload 或请求失败回滚将清理本会话的缓存。

CUDA 的 `vram_increment_mb` 估计本次基础分配。仅当同一场景、设备和编译参数全部匹配时，Studio 才扣除已驻留的几何，仍保留 320 MB 运行开销。显式 `vram_mb` 约束完整场景和当前采样块。结合 `studio_plan.gpu_estimate_mb`、实际 backend 与 fallback 判断本帧。预算估计不保证独占显卡。

## 0.3 的分块、续算与显示处理

~~~json
{"op":"render","mode":"studio","scene":{"objects":[{"id":"shell","sphere":2,"material":{"kind":"metal","roughness":0.27}}]},"preset":"precision","device":"cuda","size":[3840,2160],"max_pixels":8294400,"memory_mb":4096,"vram_mb":2048,"tile_size":[960,540],"spp":128,"seed":29,"checkpoint_every":8,"checkpoint_dir":"work/tiles","smooth_angle":25,"denoise":true,"outputs":["rgb","linear"],"out":"work/finished"}
~~~

- 只选 rgb 或 linear 时最多 16,777,216 像素，默认上限一百万，须给 max_pixels。附机器通道时上限四百万，机器通道使用直射工程几何。tile_size 可为边长或宽高。max_batch_samples 默认 4,194,304。调度结合 vram_mb 调整分块与批次。检查返回的 studio_plan、passes、backend 和 fallback。预算是估计值。分块不能消除几何、输出数组和驱动的内存开销。
- checkpoint_dir 指定本机独占目录。队列自动分配，禁止客户端设置。按有效场景、视角、采样计划、构建与后端隔离。每块独立保存累计值和进度。checkpoint_every 指保存间隔批数，默认 1，最后一批始终保存。恢复按有效检查点重算中断部分，损坏块可重算。progress.json 为进度提示。CPU 与 GPU 不互相复用已累计的样本。
- ordered_samples=true 每批每像素只取 1 个样本，固定累计顺序，适合严格续算验证。多样本批次更快，重启后可能出现浮点舍入差和少量像素量化差异。固定驱动、构建、相机、种子、采样预算与有效计划，跨硬件不承诺逐位一致。
- smooth_angle 为 0 至 89 度的阈值，按锐边划分平滑组，只改显示着色。denoise=true 要求显式 cuda 和 rgb，使用带重叠区域的 OptiX 降噪。保留线性辐射数组用于数值对照。透明、玻璃、镜面及路径采样的显示像素与工程 ID 并非一一对应。真实 4K 压力测试见 [0.3 验收](ACCEPTANCE-0.3.md)。

## 复测方法

把下面的 Python 存为 bench_studio.py，在安装了 OS Render 和 mitsuba==3.10.0 的独立环境运行。按顺序执行。在 256×192、每像素 8 次采样下，三角形解析投影的三个顶点落在连续图像坐标 (147.2,76.8)、(204.8,76.8)、(147.2,38.4)。固定 seed 后，同一投影重复运行的最大绝对差实测为 0。随机采样可能漏掉只占极少面积的角点。

```python
from time import perf_counter
import numpy as np
from os_render.studio import render
t = perf_counter()
cam = dict(eye=[0,0,3], target=[0,0,0], up=[0,1,0], span=1)
mesh = dict(vertices=[[.1,.1,0],[.4,.1,0],[.1,.3,0]], triangles=[[0,1,2]],
            material=dict(kind="plastic", color=[1.,.3,.1]))
for perspective in (True, False):
    for i in range(2):
        prev = perf_counter()
        rgb = render([mesh], dict(cam,perspective=perspective), 256, 192, dict(seed=42,spp=8))
        print(perspective, i, round(perf_counter()-prev, 4))
        assert np.isfinite(rgb).all() and rgb.shape == (192,256,3)
        mask = rgb[:,:,0] != np.float32(.28)
        y, x = np.nonzero(mask)
        print(x.min(),x.max(),y.min(),y.max())
        assert rgb[60,160,0] > rgb[60,160,2] and np.allclose(rgb[110,80], .28)
        if i:
            print("max abs", abs(last-rgb).max())
        last = rgb
```

本机单次实测，首帧调用 0.235 秒，含延迟导入和编译场景，未含 Python 启动。第二次透视 0.070 秒，两次正交 0.088 和 0.096 秒，均含重新构建场景。透视热帧约 560 万相机样本/秒。两投影均测得非环境色像素包围范围 x=147..204，y=38..76。此例大部分像素为空，吞吐不能外推至多层折射。换成 3 批、4 线程时实测回调累计 3、6、8 样本，同投影重复差仍为 0。多批平均有舍入误差，不宜再用与背景逐位相等的判断。

## 直接调用约定

- 输入网格坐标已经过世界变换。以目标为原点、垂直视野 span 为长度单位转成 float32，近远裁剪距离为其 1e-6 与 1e6 倍。透视 span 在目标平面度量。右向为观察方向叉乘 up。过小间隙、非闭合折射体、错误法向均可能产生伪影。
- material.kind 可选 diffuse 双面漫反射、metal GGX 着色理想导体、plastic 粗糙塑料、glass 介质。color 是三通道线性反射率或每界面的透射率，建议玻璃接近白色。roughness 在 0 到 1 之间，玻璃不超过 0.02 时用光滑界面，其余粗糙材质用平方映射。ior 指内部折射率。smooth 默认关闭，启用时共享顶点重建平滑着色法线，需预先拆开锐边。emission 正值乘以 color 形成正面发光。
- preset 支持 product 暖主光、precision 暗环境与强轮廓光、science 亮环境弱反差。均含均匀环境和三个相机相对矩形软光源。请让主体大致居中，过宽构图可能拍到灯箱。接触阴影需有承接几何。未自动插入地面。环境和材质均为展示用途，未做光度标定。
- 返回 H×W×3 float32 线性 RGB。独立采样与箱式滤波仅用于展示，不提供 ID、CAD 命中或光学传播证明。max_depth 默认 16。噪声随采样数量增加而降低，镜片堆叠应增加路径深度与采样。Session 在相同几何、材质、相机、后端及积分参数下复用最近一次编译场景。直接调用 studio.render 默认重建。
- seed 为无符号 32 位整数，默认 0。spp 默认 16。passes 默认为 1，最多为 spp。各批依次递增 seed 并按样本数加权。Python 可传 on_pass(累计每像素样本数, 线性图副本) 保存进度，回调抛异常可在批间停止。回调在锁内调用，请勿重入。复算应锁定版本、设备、种子、批数与样本数。
- device 默认 cpu，auto 仅在 Dr.Jit 探测到 CUDA 时选择 cuda_ad_rgb，否则回退 scalar_rgb。显式 cuda 不可用会报错，Session 在 auto 且无 on_pass 回调时可对部分设备故障退回 CPU。threads 可缩小 Dr.Jit 线程池，默认沿用当前值。后端调用串行化，完成后恢复原线程数和已选变体。建议用独立进程隔离外部 Mitsuba 调用与进程级资源预算。
