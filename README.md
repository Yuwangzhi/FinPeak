<div align="center">

# FinPeak: A Dual-Head Framework with an Opportunity-Risk-Aware Protocol for Financial Peak–Valley Forecasting

**Wangzhi Yu**<sup>1</sup>, **Peng Zhu**<sup>2</sup>, **Kerun Zhu**<sup>1</sup>, **Junsong Yuan**<sup>1</sup>, **Dawei Cheng**<sup>1,∗</sup>

<sup>1</sup> School of Computer Science and Technology, Tongji University, Shanghai, China<br>
<sup>2</sup> School of Computing and Artificial Intelligence, Shanghai Lixin University of Accounting and Finance, Shanghai, China<br>
<sup>∗</sup> Corresponding author

[![Venue](https://img.shields.io/badge/AAAI--27-Accepted%20(13.2%25)-b31b1b.svg)](https://aaai.org/)
[![Track](https://img.shields.io/badge/Track-Main%20Technical-2E4F73.svg)](https://aaai.org/)
[![Code](https://img.shields.io/badge/Code-Coming%20Soon-2F7D6E.svg)](https://github.com/Yuwangzhi/FinPeak)
[![Lab](https://img.shields.io/badge/Lab-TongjiFinLab-8C3E54.svg)](https://github.com/TongjiFinLab)
[![Homepage](https://img.shields.io/badge/Author-Homepage-5B749C.svg)](https://yuwangzhi.github.io)

</div>

---

> **FinPeak** has been accepted to **AAAI 2027** (Main Technical Track, 13.2% acceptance rate). We are preparing the training, evaluation, and backtesting code for release in this repository.

---

## Abstract

Financial time series forecasting is a fundamental and challenging task, and existing methods largely fall into two categories, stock price movement or trend forecasting and stock price return forecasting. However, both categories compress the entire holding window into a single label or endpoint value, and thus ignore the two quantities that matter most, namely the intra-window peak and valley. The intra-window peak is the largest upside a position can realize; the intra-window valley is the deepest drawdown the account must survive. Jointly forecasting both quantities is therefore especially important for controlling opportunity and risk at the moment of stock selection. We propose **FinPeak**, a dual-head framework, to address the above peak–valley forecasting problem.

(i) We propose a new task named **Financial Peak–Valley Forecasting (FPVF)**, which jointly forecasts the intra-window peak and valley as paired targets, thus carrying both the opportunity and the risk of the holding window.

(ii) We apply a **Transformer encoder** to a dual-head framework, generating the peak and valley scores for the largest upside and the deepest drawdown, respectively.

(iii) We propose an **opportunity-risk-aware protocol**, including peak neutralization, a valley penalty, and a valley filter, which converts the two scores into the final TopK portfolio.

On both Chinese and US stock markets, experiments show that the proposed task supports more effective stock selection than traditional stock price movement, trend, and return forecasting, and that FinPeak improves return and risk-adjusted performance over strong forecasting baselines across markets.

---

## Motivation: The Target–Decision Gap

Two stocks can have the same five-day return but follow very different paths. One may stay near its entry price while the other rises sharply, falls below entry, and then recovers. Figure 1 shows what each target captures:

- **Movement or trend (a)** classifies the ending price as upside, neutral, or downside.
- **Terminal return (b)** measures the change from entry to exit.
- **Financial Peak–Valley Forecasting (c)** uses every daily close in the holding window to measure the highest return and largest loss relative to entry.

<p align="center">
  <img src="assets/fig1_target_decision_gap.png" width="600" alt="A price path peaks above entry, falls below it, and recovers by the exit date.">
</p>
<p align="center"><em>Figure 1. The target–decision gap along a single price path.</em></p>

### Supervision Target Coverage (Table 1)

| Supervision Target | Payoff Scale | Reachable Upside | Interim Downside | TopK Factor |
|---|:---:|:---:|:---:|:---:|
| Movement / trend | ✗ | ✗ | ✗ | sign / trend |
| Terminal return | ✓ | ✗ | ✗ | return |
| Return + volatility | ✓ | ✗ | ✗ | return / risk |
| **FPVF (ours)** | **✓** | **✓** | **✓** | **peak / valley** |

---

## Framework Overview

<p align="center">
  <img src="assets/fig2_framework.png" width="880" alt="Figure 2: Overview of FinPeak">
</p>
<p align="center"><em>Figure 2. The shared encoder and two prediction heads learn to rank stocks during training (left). The portfolio protocol combines both scores before each rebalance (right).</em></p>

### Paired peak and valley targets

For stock $`i`$, let $`C_{i,t}`$ be its closing price on entry day $`t`$. The return after $`k`$ trading days is $`r^{k}_{i,t}=C_{i,t+k}/C_{i,t}-1`$. We define the two targets over the next $`H`$ trading days:

```math
\mathrm{peak}_{i,t} = \max_{1 \le k \le H} r^{k}_{i,t}, \qquad \mathrm{down}_{i,t} = \max\!\left(-\min_{1 \le k \le H} r^{k}_{i,t},\, 0\right)
```

The valley target is zero when every close stays at or above entry. It measures loss from the entry price, whereas portfolio drawdown measures a decline from the running peak of portfolio value.

### Dual-head forecaster

A shared Transformer encoder processes $`L=20`$ trading days of opening, high, low, and closing prices, trading volume, and trading amount for each stock. A two-layer MLP with a shared hidden layer produces upside and downside scores, $`s^{\mathrm{up}}`$ and $`s^{\mathrm{dn}}`$. Both heads learn to rank stocks against each other on the same day:

```math
\mathcal{L} = \mathcal{L}_{\mathrm{pair}}\!\big(s^{\mathrm{up}}, \rho(\mathrm{peak})\big) + \lambda_{\mathrm{dn}}\,\mathcal{L}_{\mathrm{pair}}\!\big(s^{\mathrm{dn}}, \rho(\mathrm{down})\big)
```

Here $`\rho`$ computes cross-sectional percentile ranks using double argsort. The pairwise loss compares stocks with distinct rank labels. The downside loss has weight $`\lambda_{\mathrm{dn}}=0.5`$ during training.

### Opportunity-risk-aware protocol

**1. Peak neutralization.** Each day, regress the upside scores on trailing 20-day realized volatility across stocks. Blend the raw scores and regression residuals $`\varepsilon_{i,t}`$ using their cross-sectional percentile ranks $`\mathrm{rank}_t`$ and weight $`\alpha \in [0,1]`$:

```math
\tilde{s}^{\mathrm{up}}_{i,t} = (1 - \alpha)\,\mathrm{rank}_t(s^{\mathrm{up}}_{i,t}) + \alpha\,\mathrm{rank}_t(\varepsilon_{i,t})
```

**2. Peak–valley utility.** Subtract a penalty for predicted downside. The selection weight $`\lambda \ge 0`$ is separate from the training weight $`\lambda_{\mathrm{dn}}`$:

```math
u_{i,t} = \mathrm{rank}_t(\tilde{s}^{\mathrm{up}}_{i,t}) - \lambda\,\mathrm{rank}_t(s^{\mathrm{dn}}_{i,t})
```

**3. Valley filter.** Shortlist the top $`K_c`$ stocks by neutralized peak score, $`\mathcal{C}_t = \mathrm{Top}_{K_c}(\tilde{s}^{\mathrm{up}}_{\cdot,t})`$. Within this shortlist, remove the fraction $`\phi`$ with the highest downside scores. Select the top $`K`$ remaining stocks by utility and weight them equally:

```math
\mathcal{C}^{\phi}_t = \big\{s_i \in \mathcal{C}_t : \mathrm{rank}_{\mathcal{C}_t}(s^{\mathrm{dn}}_{i,t}) \le 1 - \phi\big\}, \qquad \mathcal{P}_t = \mathrm{Top}_{K}\!\big(u_{\cdot,t}\,;\, \mathcal{C}^{\phi}_t\big)
```

---

## Experimental Results

- **Markets:** CSI300 (100 stocks), NASDAQ100 (80 stocks), and CSI500 (350 stocks).
- **Data split:** Training on 2021–2023, validation on 2024, and testing on 2025. We standardize features using training statistics only. We select $`(\alpha,\lambda,K_c,\phi)`$ separately for each market by validation Sharpe and hold them fixed during testing.
- **Model:** One Transformer layer, four attention heads, width 64 or 128, dropout 0.1, and learning rate $`10^{-3}`$.
- **Evaluation:** We average each metric over five random seeds. The default Top-10 portfolio holds $`K=10`$ equally weighted stocks for $`H=5`$ trading days. The model uses inputs through the close on day $`t`$, and the backtest assumes entry at that same close. Table 5 tests a one-day input lag.

Tables 2 and 4 report annualized return (ARR), annualized volatility (AVol), and absolute maximum drawdown (|MDD|) in percent, plus Sharpe (Sh.) and Calmar (Cal.) ratios. Arrows indicate the preferred direction. **Bold** and *italics* mark the best and second-best values in each column.

### 1. Main Comparison (Table 2)

The ten baselines predict the five-day terminal return from the same six features. FinPeak has the highest ARR, Sharpe, and Calmar in all three markets, though some baselines have lower volatility or smaller drawdowns.

**NASDAQ100:** For this market only, Table 2 applies the same causal volatility-target overlay ($`\sigma_{\mathrm{tgt}}=0.20`$) to all methods. Compared with the unadjusted FinPeak results in Table 4, the overlay reduces annualized return from 92.7% to 57.0% and maximum drawdown from 32.8% to 16.8%, while increasing Sharpe from 1.81 to 2.08.

| Method | CSI300 ARR↑ | CSI300 AVol↓ | CSI300 \|MDD\|↓ | CSI300 Sh.↑ | CSI300 Cal.↑ | NASDAQ100 ARR↑ | NASDAQ100 AVol↓ | NASDAQ100 \|MDD\|↓ | NASDAQ100 Sh.↑ | NASDAQ100 Cal.↑ | CSI500 ARR↑ | CSI500 AVol↓ | CSI500 \|MDD\|↓ | CSI500 Sh.↑ | CSI500 Cal.↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GRU | 17.1 | **16.9** | **11.3** | 1.03 | 1.56 | 31.1 | 22.8 | 19.4 | 1.29 | 1.65 | 32.8 | 23.2 | 16.3 | 1.22 | 2.17 |
| LSTM | 17.3 | 17.3 | 13.1 | 0.99 | 1.38 | 31.3 | 22.7 | 19.4 | 1.30 | 1.68 | 35.8 | 28.7 | 21.6 | 1.13 | 1.78 |
| MLP | 10.7 | 19.0 | 14.2 | 0.58 | 0.79 | 25.8 | 20.8 | *15.6* | 1.17 | 1.61 | 33.7 | 24.3 | 18.5 | 1.20 | 1.86 |
| Transformer | 21.1 | 18.1 | 13.8 | 1.12 | 1.60 | 30.3 | 20.5 | 19.0 | 1.36 | 1.63 | 25.6 | 23.9 | 16.8 | 1.06 | 1.56 |
| PatchTST | 16.7 | 18.1 | *11.7* | 0.91 | 1.40 | 29.4 | *19.7* | 17.7 | 1.36 | 1.93 | 25.0 | 22.4 | 17.7 | 1.10 | 1.43 |
| TimesNet | 17.6 | 17.8 | 12.5 | 0.98 | 1.59 | 17.3 | 19.9 | 17.8 | 0.88 | 1.08 | 32.6 | 23.2 | 18.1 | 1.31 | 1.85 |
| AMD | *22.8* | 19.7 | 14.3 | *1.15* | 1.63 | 24.0 | 19.8 | **15.2** | 1.15 | 1.60 | 39.3 | **21.5** | **14.0** | *1.56* | *3.39* |
| MCI-GRU | 20.2 | 18.5 | 13.0 | 1.08 | *1.85* | 24.3 | 21.9 | 18.0 | 1.07 | 1.37 | 31.8 | 26.5 | 20.9 | 1.15 | 1.54 |
| StockMixer | 14.8 | 17.8 | 12.5 | 0.84 | 1.24 | 18.2 | **19.4** | 19.6 | 0.93 | 1.08 | 31.7 | *22.0* | 17.3 | 1.32 | 1.98 |
| MASTER | 17.3 | *17.2* | 12.3 | 0.96 | 1.38 | *35.7* | 21.6 | 18.8 | *1.47* | *2.03* | *44.7* | 24.7 | 17.8 | 1.51 | 2.50 |
| **FinPeak** | **33.2** | 19.9 | 12.9 | **1.54** | **2.58** | **57.0** | 22.9 | 16.8 | **2.08** | **3.40** | **48.6** | 25.8 | *14.8* | **1.64** | **4.01** |

<p align="center">
  <img src="assets/fig3_backtest_curves.png" width="880" alt="Figure 3: 2025 backtest cumulative return and drawdown curves">
</p>
<p align="center"><em>Figure 3. Cumulative return (top) and drawdown from the running portfolio peak (bottom) in 2025 for (a) CSI300, (b) NASDAQ100, and (c) CSI500. Market denotes the equal-weight benchmark.</em></p>

### 2. Direct Score Ranking Quality (Table 3)

We evaluate daily stock rankings **before portfolio selection**. For the peak target, the dual-head model improves RankIC over the single-head model in all three markets. On CSI500, the single-head model has slightly higher precision at 10 (0.56 vs. 0.55). Higher values are better for all four metrics. **Bold** marks the better score in each pair.

| Target | Model | CSI300 IC | CSI300 RankIC | CSI300 ICIR | CSI300 P@10 | NASDAQ100 IC | NASDAQ100 RankIC | NASDAQ100 ICIR | NASDAQ100 P@10 | CSI500 IC | CSI500 RankIC | CSI500 ICIR | CSI500 P@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Peak** | **FinPeak** ($`s^{\mathrm{up}}`$) | **0.068** | **0.081** | **0.46** | **0.56** | **0.046** | **0.057** | **0.36** | **0.55** | **0.061** | **0.076** | **0.49** | 0.55 |
| | Single-head peak | 0.058 | 0.067 | 0.39 | 0.53 | 0.039 | 0.049 | 0.31 | 0.53 | 0.053 | 0.065 | 0.42 | **0.56** |
| **Valley** | **FinPeak** ($`s^{\mathrm{dn}}`$) | **0.075** | **0.084** | **0.48** | **0.57** | **0.050** | **0.060** | **0.39** | **0.55** | **0.066** | **0.079** | **0.51** | **0.58** |
| | PatchTST | 0.061 | 0.069 | 0.40 | 0.54 | 0.043 | 0.051 | 0.33 | 0.53 | 0.057 | 0.067 | 0.43 | 0.55 |
| **T+5** | **FinPeak** ($`s^{\mathrm{up}}`$) | **0.061** | **0.072** | **0.41** | **0.55** | **0.041** | **0.048** | **0.32** | 0.53 | 0.056 | **0.069** | **0.44** | **0.55** |
| | PatchTST | 0.054 | 0.063 | 0.37 | 0.54 | 0.037 | 0.043 | 0.29 | **0.54** | **0.058** | 0.064 | 0.41 | 0.54 |

### 3. Target & Protocol Ablation (Table 4 & Figure 4)

Table 4 compares six targets using the same backbone and **no volatility overlay**. Only the T+1 return variant rebalances daily. FinPeak has the highest Sharpe in all three markets. On CSI300, single-head peak has higher ARR (35.6% vs. 33.2%) but also a larger maximum drawdown (21.9% vs. 12.9%).

| Variant | CSI300 ARR↑ | CSI300 AVol↓ | CSI300 \|MDD\|↓ | CSI300 Sh.↑ | CSI300 Cal.↑ | NASDAQ100 ARR↑ | NASDAQ100 AVol↓ | NASDAQ100 \|MDD\|↓ | NASDAQ100 Sh.↑ | NASDAQ100 Cal.↑ | CSI500 ARR↑ | CSI500 AVol↓ | CSI500 \|MDD\|↓ | CSI500 Sh.↑ | CSI500 Cal.↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T+5 terminal return | 6.3 | *12.4* | 9.9 | 0.57 | 0.87 | 30.7 | *28.1* | 23.3 | 1.08 | 1.44 | 14.7 | **12.7** | **7.5** | 1.15 | 1.95 |
| T+1 return (daily) | 11.4 | **12.0** | **7.5** | 0.99 | 1.72 | 28.6 | **25.4** | **19.0** | 1.09 | 1.52 | 12.0 | *14.5* | 12.8 | 0.90 | 1.22 |
| T+5 terminal direction | 21.6 | 15.3 | *9.1* | *1.34* | **2.59** | 46.4 | 29.3 | *23.0* | *1.47* | *2.32* | 19.3 | 16.4 | *10.0* | 1.14 | 1.98 |
| Single-head peak | **35.6** | 32.1 | 21.9 | 1.11 | 1.63 | *65.6* | 44.6 | 32.3 | 1.35 | 2.04 | *46.1* | 42.4 | 26.4 | 1.07 | 1.72 |
| Return + volatility | 21.4 | 17.6 | 10.8 | 1.16 | 1.96 | 51.0 | 31.5 | 25.3 | 1.46 | 2.00 | 35.5 | 29.0 | 18.5 | *1.24* | *2.05* |
| **FinPeak** | *33.2* | 19.9 | 12.9 | **1.54** | *2.58* | **92.7** | 40.9 | 32.8 | **1.81** | **2.85** | **48.6** | 25.8 | 14.8 | **1.64** | **4.01** |

<p align="center">
  <img src="assets/fig4_protocol_ablation.png" width="880" alt="Figure 4: Protocol ablation across the three markets">
</p>
<p align="center"><em>Figure 4. Each panel compares the full protocol with one component removed: (a) peak neutralization, (b) valley penalty, or (c) valley filter. Percentages show the relative Calmar gain from including that component.</em></p>

### 4. Paired Robustness Checks in Sharpe (Table 5)

G1 charges a 0.1% commission plus a 5 bps half-spread per side. G2 uses inputs through the previous close. G3 compares supervision targets without the selection protocol. G4 tests how ranks handle ties. G5 compares FinPeak with the direction classifier DTML. G2, G3, and G5 use no volatility overlay. **Bold** marks the higher Sharpe in each pair.

| Group | Setting / Method | CSI300 | NASDAQ100 | CSI500 |
|:---:|---|---:|---:|---:|
| **G1** | Fee + spread: **FinPeak** | **1.37** | **1.92** | **1.44** |
| | Fee + spread: PatchTST | 0.79 | 1.24 | 0.96 |
| **G2** | 1-day input lag: **FinPeak** | **1.41** | **1.66** | **1.49** |
| | 1-day input lag: PatchTST | 0.85 | 1.31 | 1.03 |
| **G3** | No protocol: **FPVF** | **1.06** | **1.58** | **1.27** |
| | No protocol: T+5 return | 0.57 | 1.08 | 1.15 |
| **G4** | Tie rule: Avg. ranks | 1.51 | 2.03 | 1.60 |
| | Tie rule: **Double-argsort** | **1.54** | **2.08** | **1.64** |
| **G5** | **FinPeak** | **1.54** | **1.81** | **1.64** |
| | DTML (direction) | 1.12 | 1.38 | 1.21 |

### Limitations

FinPeak ranks stocks by the magnitude of the peak and valley over a fixed horizon. It does not predict the timing or order of these extremes or track multiple local peaks and valleys. The two heads interact only through a shared representation, and the portfolio uses fixed selection rules and equal weights.

---

## Citation

If you find **FinPeak** helpful for your research, please consider citing our paper:

```bibtex
@inproceedings{yu2027finpeak,
  title     = {{FinPeak}: A Dual-Head Framework with an Opportunity-Risk-Aware Protocol for Financial Peak--Valley Forecasting},
  author    = {Yu, Wangzhi and Zhu, Peng and Zhu, Kerun and Yuan, Junsong and Cheng, Dawei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

---

## Acknowledgments

This work was supported by the National Natural Science Foundation of China (Grant No. 62472317) and the Fundamental Research Funds for the Central Universities. The computational experiments on open-source data presented in this paper were supported by the Tongji University Intelligent Computing Center.

---

## Related Works from Our Group

Explore more time-series and financial AI research from **Wangzhi Yu** and **[TongjiFinLab](https://github.com/TongjiFinLab)**:

### Related Works by Wangzhi Yu
- **PeakFocus (2026):** *PeakFocus: Bridging Peak Localization and Intensity Regression via a Unified Multi-Scale Framework for Electricity Load Forecasting* — [[arXiv]](https://arxiv.org/abs/2605.21550)
- **LLM4TS Survey (2026):** *Large Language Models for Time Series Analysis: Methodologies, Applications, and Emerging Challenges* — [[TechRxiv]](https://www.techrxiv.org/doi/full/10.36227/techrxiv.176703979.99494698/v2) [[Awesome-TS-Forecasting]](https://github.com/TongjiFinLab/awesome-time-series-forecasting)
- **IDDGCN (Information Sciences 2024):** *Interactive Dynamic Diffusion Graph Convolutional Network for Traffic Flow Prediction* — [[DOI]](https://doi.org/10.1016/j.ins.2024.120938)
- **GSTC-Unet (ESWA 2023):** *GSTC-Unet: A U-Shaped Multi-Scaled Spatiotemporal Graph Convolutional Network with Channel Self-Attention Mechanism for Traffic Flow Forecasting* — [[DOI]](https://doi.org/10.1016/j.eswa.2023.120724)

### Selected Financial & Time-Series Works from TongjiFinLab
- **FinTSB (FCS 2026):** *A Comprehensive and Practical Benchmark for Financial Time Series Forecasting* — [[GitHub]](https://github.com/TongjiFinLab/FinTSB)
- **FinMamba (CIKM 2026):** *FinMamba: Market-Aware Graph Enhanced Multi-Level Mamba for Stock Movement Prediction* — [[GitHub]](https://github.com/TongjiFinLab/FinMamba)
- **TimeFilter (ICML 2025):** *TimeFilter: Patch-Specific Spatial-Temporal Graph Filtration for Time Series Forecasting* — [[GitHub]](https://github.com/TROUBADOUR000/TimeFilter)
- **AMD (AAAI 2025):** *Adaptive Multi-Scale Decomposition Framework for Time Series Forecasting* — [[DOI]](https://doi.org/10.1609/aaai.v39i16.33908)
- **MGGAL (IEEE TKDE 2025):** *Financial Time Series Prediction with Multi-Granularity Graph Augmented Learning* — [[DOI]](https://doi.org/10.1109/tkde.2025.3607005)
- **MCI-GRU (Neurocomputing 2025):** *MCI-GRU: Stock Prediction Model Based on Multi-Head Cross-Attention and Improved GRU* — [[DOI]](https://doi.org/10.1016/j.neucom.2025.130168)
- **LSR-IGRU (CIKM 2024):** *LSR-IGRU: Stock Trend Prediction Based on Long Short-Term Relationships and Improved GRU* — [[DOI]](https://doi.org/10.1145/3627673.3680012)
- **THGNN (CIKM 2022):** *Temporal and Heterogeneous Graph Neural Network for Financial Time Series Prediction* — [[GitHub]](https://github.com/TongjiFinLab/THGNN)

<details>
<summary><b>Click to expand BibTeX for related works from our group</b></summary>

```bibtex
@misc{yu2026peakfocus,
  author        = {Yu, Wangzhi and Zhu, Peng and Zhao, Qing and Jiang, Yiwen and Cheng, Dawei},
  title         = {{PeakFocus}: Bridging Peak Localization and Intensity Regression via a Unified Multi-Scale Framework for Electricity Load Forecasting},
  year          = {2026},
  eprint        = {2605.21550},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}

@article{yu2026llm4ts,
  author  = {Yu, Wangzhi and Cheng, Dawei and Zhu, Lizhao and Jiang, Changjun},
  title   = {Large Language Models for Time Series Analysis: Methodologies, Applications, and Emerging Challenges},
  journal = {TechRxiv preprint},
  year    = {2026},
  doi     = {10.36227/techrxiv.176703979.99494698/v2}
}

@article{hu2026fintsb,
  author  = {Hu, Yifan and Li, Yuante and Liu, Peiyuan and Zhu, Yuxia and Li, Naiqi and Dai, Tao and Xia, Shutao and Cheng, Dawei and Jiang, Changjun},
  title   = {A Comprehensive and Practical Benchmark for Financial Time Series Forecasting},
  journal = {Frontiers of Computer Science},
  volume  = {20},
  number  = {10},
  eid     = {2010629},
  year    = {2026},
  doi     = {10.1007/s11704-026-51064-5}
}

@inproceedings{hu2026finmamba,
  author    = {Hu, Yifan and Liu, Peiyuan and Li, Yuante and Cheng, Dawei and Li, Naiqi and Dai, Tao and Bao, Jigang and Xia, Shu-Tao},
  title     = {{FinMamba}: Market-Aware Graph Enhanced Multi-Level {Mamba} for Stock Movement Prediction},
  booktitle = {Proceedings of the 35th ACM International Conference on Information and Knowledge Management (CIKM)},
  pages     = {1652--1663},
  year      = {2026},
  doi       = {10.1145/3799682.3840638}
}

@inproceedings{hu2025timefilter,
  author    = {Hu, Yifan and Zhang, Guibin and Liu, Peiyuan and Lan, Disen and Li, Naiqi and Cheng, Dawei and Dai, Tao and Xia, Shu-Tao and Pan, Shirui},
  title     = {{TimeFilter}: Patch-Specific Spatial-Temporal Graph Filtration for Time Series Forecasting},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  pages     = {24893--24911},
  year      = {2025}
}

@inproceedings{hu2025adaptive,
  author    = {Hu, Yifan and Liu, Peiyuan and Zhu, Peng and Cheng, Dawei and Dai, Tao},
  title     = {Adaptive Multi-Scale Decomposition Framework for Time Series Forecasting},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  volume    = {39},
  pages     = {17359--17367},
  year      = {2025},
  doi       = {10.1609/aaai.v39i16.33908}
}

@article{zhu2025mggal,
  author  = {Zhu, Peng and Li, Yuante and Liu, Qinyuan and Cheng, Dawei and Jiang, Changjun},
  title   = {Financial Time Series Prediction with Multi-Granularity Graph Augmented Learning},
  journal = {IEEE Transactions on Knowledge and Data Engineering},
  volume  = {37},
  number  = {11},
  pages   = {6436--6449},
  year    = {2025},
  doi     = {10.1109/tkde.2025.3607005}
}

@article{zhu2025mcigru,
  author  = {Zhu, Peng and Li, Yuante and Hu, Yifan and Xiang, Sheng and Liu, Qinyuan and Cheng, Dawei and Liang, Yuqi},
  title   = {{MCI-GRU}: Stock Prediction Model Based on Multi-Head Cross-Attention and Improved {GRU}},
  journal = {Neurocomputing},
  volume  = {638},
  eid     = {130168},
  year    = {2025},
  doi     = {10.1016/j.neucom.2025.130168}
}

@inproceedings{zhu2024lsrigru,
  author    = {Zhu, Peng and Li, Yuante and Hu, Yifan and Liu, Qinyuan and Cheng, Dawei and Liang, Yuqi},
  title     = {{LSR-IGRU}: Stock Trend Prediction Based on Long Short-Term Relationships and Improved {GRU}},
  booktitle = {Proceedings of the 33rd ACM International Conference on Information and Knowledge Management (CIKM)},
  pages     = {5135--5142},
  year      = {2024},
  doi       = {10.1145/3627673.3680012}
}

@inproceedings{xiang2022thgnn,
  author    = {Xiang, Sheng and Cheng, Dawei and Shang, Chencheng and Zhang, Ying and Liang, Yuqi},
  title     = {Temporal and Heterogeneous Graph Neural Network for Financial Time Series Prediction},
  booktitle = {Proceedings of the 31st ACM International Conference on Information and Knowledge Management (CIKM)},
  pages     = {3584--3593},
  year      = {2022},
  doi       = {10.1145/3511808.3557089}
}
```

</details>

---

## Contact

For questions or collaboration, please contact **Wangzhi Yu** ([wangzhiy@tongji.edu.cn](mailto:wangzhiy@tongji.edu.cn)).
