# 泊松图像编辑

在仓库根目录初始化 Git 子模块，再进入 `code/`。父仓库锁定 OpenCV 4.10.0 和 Eigen 3.4.0 的具体提交。切换父仓库版本后再次执行子模块更新命令。

```sh
git submodule update --init --recursive
git submodule status
cd code
```

使用 C++17 和 CMake 3.20 以上。`third_party/eigen` 提供头文件，CMake 从 `third_party/opencv` 静态编译 core、imgcodecs、imgproc。首次编译耗时较长，后续使用同一构建目录增量编译。运行时无需设置 OpenCV DLL 路径。

课程输入单独提供。运行样例或实验前，把 `01_seamless_cloning/` 至 `08_feature_exchange/` 八个原始目录放在 `code/` 同级。每组需要 `bg.png` 和 `mask.png`，01、02、07、08 还需要 `fg.png`。保留原始目录名和图像尺寸。`reference/` 仅供目视对照。离线构建时应提前准备好两个子模块的源码。

## Windows x64

本机使用 Visual Studio 2022 Build Tools 的 MSVC 19.44。在 Developer PowerShell 中运行，确保 CMake 和 CTest 在 PATH 中。

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --parallel 5
ctest --test-dir build -C Release --output-on-failure
./build/Release/poisson_fusion.exe --help
```

实验脚本另需 Python。Windows 11 x64 的验证环境为 Python 3.14.7、NumPy 2.5.5、Pandas 3.1.2、Matplotlib 3.11.2 和 Pillow 13.0.0。

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install numpy pandas "matplotlib>=3.7" pillow
```

## Linux

以下是单配置生成器的构建方式。本次实际验证平台为 Windows x64。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/poisson_fusion --help
```

## 运行样例

以下命令在 `code/` 下用 PowerShell 运行。基本调用为 `./poisson_fusion source.jpg target.jpg mask.png out.jpg mode`。源图与目标图需要同尺寸并已配准。`mask.png` 是目标图坐标下的 8 位单通道二值图，255 表示选区，0 表示已知区域。空选区直接返回工作目标图，全白选区缺少固定边界，程序会报错。输入、输出和日志须使用不同路径，输出目录需事先存在。

模式 0 使用源图差分，模式 1 默认逐通道比较两图差分的绝对值。追加 `--mixed rgb` 可按 RGB 差分向量的长度统一选择来源。幅值相同时选源图。选区外一致性检查使用 PNG，JPEG 编码会引入误差。

```powershell
$exe = "./build/Release/poisson_fusion.exe"
& $exe ../01_seamless_cloning/fg.png ../01_seamless_cloning/bg.png ../01_seamless_cloning/mask.png 01.png 0
& $exe ../02_mixed_gradients/fg.png ../02_mixed_gradients/bg.png ../02_mixed_gradients/mask.png 02.png 1
& $exe edit flatten ../03_texture_flattening/bg.png ../03_texture_flattening/mask.png 03.png
& $exe edit illuminate ../04_illumination/bg.png ../04_illumination/mask.png 04.png
& $exe edit tile ../05_seamless_tiling/bg.png ../05_seamless_tiling/mask.png 05.png
& $exe edit decolor ../06_color_editing/bg.png ../06_color_editing/mask.png 06_A.png
& $exe edit recolor ../06_color_editing/bg.png ../06_color_editing/mask.png 06_B.png
./.venv/Scripts/python.exe experiments/run_examples.py --exe $exe --cases all
```

`flatten` 以灰度低于 100 的选区像素标记笔画。`illuminate` 在对数亮度上求解，按新旧亮度比恢复 RGB。`decolor` 使用灰度背景，`recolor` 以 RGB 系数 (1.5, 0.5, 0.5) 构造源图。

`tile` 适用于已滚移半周期、接缝位于中央十字的纹理。命令仍校验二值 mask 的格式和尺寸，求解范围由图像尺寸决定，空选区和全白选区也按整块处理。程序将中央相邻两行、两列分别固定为对边均值，四个交点取共同均值，沿外缘周期连接，用原图差分重建其余像素。05 的求解区域为 510×510，原十字选区外的像素也会改变。样例脚本逐像素检查两组对边是否相等。

脚本将 PNG、局部对照和 2×2 平铺图保存在 `results/images/`。`results/metrics/examples/` 包含命令、裁剪框、计时和残差。04 的 JSON 记录选区亮度分位数和至少一个通道达到 255 的像素比例。05 的 JSON 记录中央切口和跨块边界处相邻像素的 RGB 平均绝对差分。

## 迭代求解

默认求解器是 `ldlt`。普通克隆、混合梯度和选区编辑都可追加 `--solver gs` 或 `--solver cg`。以下命令记录样例 02 的 CG 收敛过程。

```powershell
& $exe ../02_mixed_gradients/fg.png ../02_mixed_gradients/bg.png ../02_mixed_gradients/mask.png 02_cg.png 1 --solver cg --rtol 1e-6 --atol 1e-10 --max-iter 10000 --metrics cg.csv --history cg_history.csv
```

示例使用默认阈值和轮数上限。每个通道以目标图选区内的值为初值，真实残差满足 $\|b-Ax\|_2\leq\max(\mathrm{atol},\mathrm{rtol}\|b\|_2)$ 时收敛。右端全零时相对残差列留空。任一通道达到上限仍未收敛时，程序返回非零状态，保留诊断数据并跳过图像写入。

`cg.csv` 记录配置和各阶段耗时，`cg.csv.channels.csv` 记录各通道的初始残差、最终残差与停止原因。`cg_history.csv` 从第 0 轮开始记录真实残差，时间为各通道自求解开始累计的毫秒数。性能计时实验省略 `--history`，避免 CG 每轮额外计算真实残差。

### 预条件共轭梯度

`pcg-ssor` 和 `pcg-icc` 共用 CG 迭代过程。前者通过前代和回代应用 SSOR，松弛因子 `--omega` 默认为 1，取值严格在 0 和 2 之间。后者使用 Eigen 的 `IncompleteCholesky`。同一张图的三个通道共用一次预处理。

```powershell
& $exe ../02_mixed_gradients/fg.png ../02_mixed_gradients/bg.png ../02_mixed_gradients/mask.png 02_ssor.png 1 --solver pcg-ssor --omega 1.5 --metrics ssor.csv
& $exe ../02_mixed_gradients/fg.png ../02_mixed_gradients/bg.png ../02_mixed_gradients/mask.png 02_icc.png 1 --solver pcg-icc --metrics icc.csv
```

比较求解耗时时，对每次运行先将 `setup_ms` 和 `solve_ms` 相加，再取重复运行的中位数。前者包含 SSOR 对角提取或 ICC 分解，后者包含每轮预条件操作。`total_ms` 还包括引导场、编号、装配和结果写回。

### 多重网格

```powershell
& $exe edit tile ../05_seamless_tiling/bg.png ../05_seamless_tiling/mask.png 05_mg.png --solver mg --levels 10 --smooth 2 --metrics mg.csv --history mg_history.csv
```

`--levels` 限制总层数，包含最细层。`--smooth` 指定每个 V-cycle 在各非最粗层上分别做几次前向和反向 Gauss–Seidel 扫描。两项均取正整数，示例使用默认值。

每粗化一次，原图上的网格间距加倍。双线性插值只使用在当前单元内沿选区四邻域可达的粗点，剩余权重归一化。没有可用粗点时，把该像素提升为独立粗点。用延拓矩阵 $P$ 构造粗层矩阵 $P^TAP$，把残差 $b-Ax$ 限制到粗层求解误差，再延拓回细层修正当前解。各通道共用网格层次和最粗层的 LDLT 分解，建层和分解耗时计入 `setup_ms`。

`mg.csv.levels.csv` 从第 0 层开始记录未知量数、非零元数、粗点总数和其中的提升点数。未知量数降至 256 及以下、达到层数上限或粗化后规模未减小时，分别记为 `coarse_limit`、`level_limit`、`no_reduction`。`mg.csv` 的 `actual_levels` 记录实际层数。只有一层时，`method` 为 `single_level_ldlt`，通道表的迭代次数留空。多层时每轮对应一次 V-cycle。

## 复现实验

保持 CMake 默认的 `BUILD_TESTING=ON` 并构建全部目标。脚本从主程序同目录查找 `test_assembly` 和 `solver_comparison`。后者用同一份线性系统计算待测解和 LDLT 参考解，在图像舍入前比较误差。无参数运行时检查已知解。指定样例时，06 使用 `decolor`，08 使用正向克隆。

```powershell
./build/Release/solver_comparison.exe
./build/Release/solver_comparison.exe --case 02 --solver cg --rtol 1e-6
./.venv/Scripts/python.exe experiments/benchmark.py --exe $exe --pilot
./.venv/Scripts/python.exe experiments/benchmark.py --exe $exe --suite all --repeat 3
./.venv/Scripts/python.exe experiments/plot_results.py --input results/metrics --output results/figures
```

预跑使用 32×32 方形和样例 02、05，另用一次只允许扫描一轮的 GS 验证失败记录。05 整块重建时，若 GS 达到迭代上限，预跑将该次记录列入 `summary.json` 的 `iteration_limits`，跳过此配置的后续重复和精度比较。全量实验使用固定随机种子 2026，方形和等面积选区共用 1024×1024 的输入图。每个计时配置预热一次，正式计时至少三次。逐轮曲线单独采集。仅核对真实选区收敛状态时执行一次，已有计时配置可直接复用。GS 达到上限时，批处理保留该次诊断并继续执行。

`results/metrics/` 下每次生成独立的 `pilot_…` 或 `suite_…` 目录。绘图默认读取最近完成的全量批次，也可追加 `--run-id` 和完整的 `suite_…` 目录名。图表写入 `results/figures/` 下同名子目录，`sources.json` 记录图表来源。

| 实验 | 数据与图表 |
| --- | --- |
| E1、E5 | 批次目录的 `01_assembly.csv` 和 `05_accuracy.csv`，分别给出小系统各项和量化前误差。零解使用绝对误差。 |
| E2–E4 | `images/` 和 `metrics/examples/` 中的图片、命令和裁剪框。`03_mixed.csv` 按选区像素指向有效邻居的有向边统计。 |
| E6–E9 | `history.csv` 记录每通道真实残差，`levels.csv` 记录网格层次。图表目录包含时间曲线、耗时分解、PCG 加速比和 MG 参数对照。 |
| E10–E11 | `10_shapes.csv` 保留通道停止原因。`11_tolerance.csv` 对照 CG 的浮点误差与 PNG 像素差。 |

复核单次数据时，用 `runs.csv` 的 `run_id` 找到同名子目录，查看 `command.json`、`run.csv`、`run.csv.channels.csv` 和 `stderr.txt`。命令以该子目录为工作目录。`channels.csv` 的 `accuracy_id` 指向对应的独立精度实验。`wall_ms` 是进程墙钟时间，包含启动和文件读写。`total_ms` 统计程序内部从构造编辑问题到写回的计算时间。`environment.json` 和 `summary.json` 分别记录环境和批次耗时。
