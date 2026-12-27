# AstroPilot

**0.2 · [档案回放实验室](LAB.md)**　运行 `python -m pilot`，打开 `out/lab/index.html`。用真实 Kepler 与 K2 光变、K2-131 和 Gaia BH1 视向速度，对比多目标预算策略、注入与打乱对照。支持本地 GaiaSource 分区检查及自定义观测窗口。下方保留 0.1 单目标基线。

**下一次光谱观测，选哪一天？** 用 Kepler 真实光变搜索凌星，再用 Gaia BH1 的历史光谱回放有限预算下的选时决策。

A reproducible transit search and single-target radial-velocity scheduling experiment. Two independent archive cases, CPU only, no API key.

![Kepler folded transit and Gaia BH1 FEROS replay](preview.svg)

[逐轮决策记录](results.json) · [算法](astropilot.py) · [测试](test_pilot.py) · [MIT](LICENSE)

## 快速复现 / Quick start

Python 3.11，建议使用独立虚拟环境。在仓库根目录执行

```sh
python -m pip install -r requirements.txt
python astropilot.py
python -m unittest -v
python astropilot.py --offline --budget 1 --out one_visit
```

Open **out/index.html** locally. Expand a visit to see each eligible time, its uncertainty before selection, the observed velocity and the revised period. The last command replays with one visit. Budgets range from 0 to 3. The first run fetches two public files and checks SHA-256. With a populated data/ directory, use --offline. To cache manually, save the two URLs in [results.json](results.json) under their original filenames. Changed bytes stop the run.

## 真实数据怎样变成决策

**Kepler · KIC 10666592**　从短曝光 FITS 读取 PDCSAP 通量和误差，剔除质量标记非零、非有限及误差非正的记录。用中位数归一化，带权 Box Least Squares 在 1–4 天搜索，网格间距 0.001 天。按最佳周期折叠，报告奇偶深度、持续时间及覆盖事件数。图中只显示凌星附近的相位。箱形深度是诊断量，不能替代物理半径拟合或排除食双星。

**Gaia BH1 · FEROS**　从多仪器表单取 FEROS，按 HJD 排序。前 35 次拟合初始轨道，接下来 15 次按时间分为三组，每组最多选择一次，末尾 3 次仅用于评估。规划器每轮只用已选数据和可选时刻。选中一个时刻后读取其速度与误差，重新拟合，整组其余时刻随即失效。预算不足时只走前几组。

模型为单线开普勒轨道，按表中误差加权，初始多起点最小二乘，更新从上轮解开始。这里已知目标身份，周期限定 160–210 天。参数依次为周期（天）、偏心率、HJD 2459800 的平近点角、近星点幅角（弧度）、半振幅和系统速度（km/s）。预测方差采用局部线性近似 J C Jᵀ，C 为加权拟合雅可比正规矩阵的伪逆。假设未来观测成本相同、测量噪声相同，adaptive 选预测模型标准差最大的时刻。它不读取未来实测误差。first 和 middle 分别固定选每组最早和居中的时刻。

## 示例结果 / Reference run

[完整输出及数据指纹](results.json) · NumPy 2.4.6 / SciPy 1.15.3 / Astropy 8.0.1

| 任务 | 参考输出 |
|---|---:|
| Kepler BLS 网格峰 | 2.204 d |
| FEROS 自适应更新后周期 | 185.39 d |
| adaptive · 留出 RV RMSE | 0.141 km/s |
| first · 留出 RV RMSE | 0.242 km/s |
| middle · 留出 RV RMSE | 0.272 km/s |

**范围**　这是一个已知双星、三个留出时刻的历史案例。观测日程本身带有历史选择效应。局部方差不覆盖多峰解、恒星活动和全部仪器系统误差。此例不足以证明策略普遍占优。两条流程独立，未接入 Gaia DR4 历元天体测量、跨目标调度、LLM 或真实望远镜，也不据此证认黑洞。

## Sources & credit

- NASA Kepler photometry via [Astropy example data](https://github.com/astropy/astropy-data/tree/gh-pages/timeseries). [Astropy BLS](https://docs.astropy.org/en/stable/timeseries/bls.html).
- Nagarajan et al. (2024), *ESPRESSO Observations of Gaia BH1*, [companion data repository](https://github.com/pranav-nagarajan/Gaia-BH1-Precision-RVs). We use the FEROS subset of all_data.csv, preserving the published HJD convention.
- MIT covers the original code. The upstream datasets remain with their providers and are downloaded separately. Please cite the original data providers when using these measurements.
