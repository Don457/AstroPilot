# AstroPilot 0.2 · 档案回放实验室

**先看** 本地生成的 out/lab/index.html。拖动预算，切换星历或策略，展开各轮查看当时有哪些可选时刻、为什么选择这一条、返回了什么速度。决策完全可重放，未接入真实望远镜、远端模型或外部账户。

## 复现

使用 Python 3.11 与独立环境，在仓库根目录安装 requirements.txt。可选本地 Parquet 检查还需 pyarrow。首次运行下载 [固定清单](pilot/sources.json) 所列数据并逐一校验 SHA-256。若希望缩减下载量，先用 --no-controls。未提供下载自动执行代码的功能。

```sh
python -m pilot
python -m pilot --offline --bh-cost 2 --planet-cost 1 --jitter 15 --out out/unequal
python -m pilot.plan windows.example.csv --budget 30
python -m unittest -v
```

--offline 禁止联网并在缓存缺失时中止。若上一步跳过对照，离线运行也需加入 --no-controls。原版回归测试另需运行 python astropilot.py 获取原版短曝光数据，否则原版档案测试跳过。out/lab/report.json 为结构化结果，events.jsonl 每行一个动作，manifest.json 记录代码、数据、环境和产物摘要。不同平台浮点末位可能有差别。

## A · 从光变到速度

- Kepler Q1 的三个 KIC 目标在固定 1–6 天网格上做带误差的 BLS。它们是预选样例，非随机巡天样本。K2-131 用 0.366–0.373 天窄窗，属于定向复查。光变文件的 TIME 加 2454833 得到近似 BJD 时间轴，不能与 BH1 的 HJD 直接对齐。
- 保留质量位为零、误差为正、通量为正的有限观测。Kepler 与 K2 分别采用 61 与 25 点中值趋势和 5% 与 0.3% 的相对偏差截断。这是示例专用配置，深事件可能被删。奇偶事件以每次事件的中位深度比较，反相窗口检查相位 0.5，不能排除偏心食双星、邻星混光或仪器伪信号。BLS 峰值和箱形深度不等于物理参数的无偏估计。
- [注入测试](pilot/validation.py)用 KIC 8191672 的实际时间、质量位与测光误差构造模拟通量，注入后才执行同一套清洗。零深度不评命中。它不是在真实残差上测出的巡天完备度。另对 LEO-Vetter 三组教学指标表施加相同规则，记录缺失、覆盖、MES 和奇偶检验每一步的留存，未运行上游完整分类器。阈值用于敏感性演示。
- K2-131 的 HARPS-N 序列采用常数零点加带符号正弦项，圆轨道、固定星历。比较本次测光估计和 [RadVel 示例星历](https://github.com/California-Planet-Search/radvel/blob/47a3e2d684608f7c572316e2c3876338f19372b4/example_planets/k2-131.py#L50-L52)。默认额外白噪声 15 m/s 是实验设定，可用 --jitter 改动。忽略相关恒星活动及星历协方差，不据此报行星质量。PFS 与 HARPS-N 零点不同，PFS 未混入拟合。

## B · 休眠黑洞参考系统

Gaia BH1 的 FEROS 速度沿用 [原版开普勒求解器](astropilot.py)，已知目标的周期先验为 160–210 天。报告中参数顺序为周期、偏心率、HJD 2459800 时的平近点角、近星点幅角、半振幅与系统速度。全样本事后计算 f(M)=P K³(1−e²)^(3/2)/(2πG)，用 SI 单位换算到太阳质量。这个量同时依赖可见星、不可见伴星和倾角。独立仪器只用最早约三分之一的点估计常数零点，再检查余下的残差。未统一时间标准或拟合额外仪器系统项，不能作高精度黑洞性质判定。

可选本地模式：

```sh
python -m pilot --offline --gaia path/to/GaiaSource.parquet --out out/local
```

仅统计给定分区按 G 星等的有限 RV 覆盖，有限值不等于可用光谱。取前 200 个位置及自行完整的源，在假设零视向速度、相同距离下，用 Astropy 构造 J2000 对照位置，和 [astro-mcp 的匹配模块](https://github.com/Don457/astro-mcp/pull/1) 做自行改正前后几何自洽检验。非独立第二巡天，不产生新天体候选。模块对应 Don457/astro-mcp 的 67fd045，保留 MIT 许可。输入未包含逐次沿扫描数据时，不能开展 Gaia 历元轨道反演。

## 决策协议

两套档案跨年份，按各自的时间先后映射成三个**虚拟轮次**，并不表示两颗星同时可见。BH1 从 35 个训练点开始，随后每轮 5 个时刻可选，最后 3 点留出。K2-131 从 13 点开始，三组分别 8、5、6 个可选时刻，最后 7 点留出。每轮至多取一个目标的一次测量，该轮其余时刻失效。预算按正整数成本扣减。没有可行动作即停止。

对每个时刻计算局部预测方差 v = J C Jᵀ。按标量线性高斯近似将 0.5 log(1+v/s²) 除以成本，s 来自初始测量误差中位数及设定的额外噪声。实际选择前不读取未来实测误差。gain 取单位成本增益最大，rotate 轮换目标再最大化增益，fixed 轮换后选数组中点。仅比较每个目标各自的留出误差，禁止将不同速度单位相加。信息增益不是分类成功率，贪心算法可能让一个目标得不到任何观测，三轮不能证明策略普遍占优。

## 使用自定义窗口

[样表](windows.example.csv) 中每行给出 target、jd、scale、cost、forecast_sigma。仅支持 Gaia BH1（HJD、km/s）和 K2-131（BJD、m/s）。每个时刻必须晚于本目标档案末条记录，成本和预算同单位。默认已完成台址、日夜、月距、天气及可见性过滤。示例为假设时刻，未验证可见性。规划模式使用全档案和参考星历，单独给出下一次推荐及可负担性排序。跨度越长，固定星历假设越危险。仅用于比较，不可直接投递观测申请。

## 资料

- [Kepler 数据档案](https://archive.stsci.edu/missions/kepler/) · [K2 数据档案](https://archive.stsci.edu/missions/k2/) · [Dai et al. 2017](https://ui.adsabs.harvard.edu/abs/2017AJ....154..226D/abstract)
- [Nagarajan et al. 的论文](https://arxiv.org/abs/2312.05313) · [配套速度表](https://github.com/pranav-nagarajan/Gaia-BH1-Precision-RVs)
- [LEO-Vetter 教学数据](https://github.com/mkunimoto/LEO-Vetter/tree/26c665699a7ecc41d9e3765feba421e117226f70/tutorials) · [RadVel](https://github.com/California-Planet-Search/radvel)
- 数据及上游代码权利由各自提供方保留。使用测量结果时请引用原始数据和研究。

## OrbitTriage 交换格式

运行 python -m pilot.export 将已校验缓存转换到 out/orbitriage。bridge.json 记录文件摘要、时间约定和星历。测光包含 day,flux,sigma。速度包含 day,rv_kms,sigma_kms，分 train、round1 至 round3 和 holdout。HARPS-N 按 BJD 处理，FEROS 为 HJD。不可直接拼接时间轴。K2-131 周期短于队友默认搜索范围，须用定向星历。输出不含 Gaia 沿扫描残差，不能直接传给天体测量联合拟合。数据保持本地。
