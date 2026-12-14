# Week 5 Empirical Calibration & Favorite-Longshot Bias (FLB) EDA

- **Dataset perimeter**: `historical_v1` (`670` clean point-in-time market snapshots: Polymarket `N=320` / `G=248`, Kalshi `N=350` / `G=239`; evaluated strictly separately per venue, never pooled).
- **Statistical configuration**: event-level cluster-bootstrap `n_resamples=2000`, `seed=42`, exploratory logit GLM cluster threshold `G >= 20`, logit clipping `eps=1e-06`, `exploratory_in_sample=True`.
- **Reproducibility**: generated deterministically by `research/04_build_report.py` from `reports/eda_artifacts/01_audit_strata.json`, `reports/eda_artifacts/02_flb_stratified.json`, and `reports/figures/fig01..04_*.png` (zero hand-copied metrics).

## 1. Executive Summary & Dataset Integrity Audit

### Executive Summary

Empirical calibration diagnostics on the leakage-free `historical_v1` backfill reveal **two structurally distinct pricing regimes** across Polymarket and Kalshi that cannot be pooled:

1. **Polymarket (`N=320`, `G=248`) — High Sharpness with Mild Classic FLB (`β > 1`)**: Raw Brier Score is `0.0586` (95% CI `[0.0392, 0.0797]`), Log-Loss is `0.2054` nats, and uniform ECE is `0.0449`. The venue exhibits near-zero global bias (`ō - p̄ = -0.0037`, 95% CI `[-0.0240, +0.0176]`) and a mildly steep exploratory logit calibration slope (`α = +0.0308`, `p₀ = 0.8718`; `β = 1.2946`, `p₁ = 0.0876`; Spiegelhalter `z = -2.034`, `p = 0.0419`). Apparent classic FLB concentrates in `low_vol` (`β = 3.5671`, `p₁ = 0.0302`) and long-horizon `>30d` contracts (`β = 4.0863`, `p₁ = 0.0634`), whereas `mid_vol` and non-truncated `high_vol` markets sit close to `β ≈ 1.0`.
2. **Kalshi (`N=350`, `G=239`) — Lower Resolution with Statistically Significant Over-Confidence / Inverse-FLB (`β < 1`)**: Raw Brier Score is `0.2182` (95% CI `[0.1904, 0.2437]`), Log-Loss is `0.6167` nats, and uniform ECE is `0.0719`. Unlike Polymarket, Kalshi displays a significantly flat calibration slope (`α = -0.1339`, `p₀ = 0.4305`; `β = 0.6831`, `p₁ = 0.0035`; Spiegelhalter `z = +3.655`, `p = 0.0003`). Miscalibration is concentrated in the intermediate-high probability band `[0.60, 0.90)` (`N=91`, `G=68`, `ō - p̄ = -0.1871`, 95% CI `[-0.3100, -0.0594]`), where `economics` accounts for `54.2%` of the negative bias despite comprising only `G=12` event clusters.

### Dataset Perimeter & Integrity Audit (`historical_v1`)

| Venue | `N` | `G` | `N / G` | Snapshot Window (UTC) | Resolution Window (UTC) | `ō` | `p̄` | Truncated Trades | Volume Range (`min / med / max`) | Guards |
|:---|---:|---:|---:|:---|:---|---:|---:|---:|:---|:---|
| **Polymarket** | 320 | 248 | 1.29 | `2026-03-07` → `2026-12-01` | `2026-06-30` → `2026-12-06` | 0.4094 | 0.4131 | 17.8% | `$1,110.33 / $11,161.70 / $3,044,277.63` | `PASS (9/9)` |
| **Kalshi** | 350 | 239 | 1.46 | `2026-05-20` → `2026-12-06` | `2026-06-11` → `2026-12-07` | 0.4971 | 0.5284 | 0.0% | `$1,007.21 / $7,881.98 / $6,127,191.22` | `PASS (9/9)` |

#### Pillar 1 Anti-Leakage & Hard Invariant Verification

| Guard Check | Polymarket | Kalshi |
|:---|:---|:---|
| Pillar 1 `hist_yes_bid` / `hist_yes_ask` dropped | `PASS` | `PASS` |
| No post-resolution / settlement leakage columns | `PASS` | `PASS` |
| Pre-resolution buffer `end_time_utc - snapshot_ts_utc >= 2h` | `PASS` | `PASS` |
| Strictly positive time-to-resolution (`tau_days > 0`) | `PASS` | `PASS` |
| Point-in-time volume floor (`vol_usd_le_t >= $1,000`) | `PASS` | `PASS` |
| Midpoint bounds (`p_mkt in [0.01, 0.99]`) | `PASS` | `PASS` |
| Binary realized outcomes (`outcome_y in {0, 1}`) | `PASS` | `PASS` |
| Unique `(venue, market_id)` snapshots (0 duplicates) | `PASS` | `PASS` |
| Strict single-venue isolation (never pooled) | `PASS` | `PASS` |

Both venue Parquets pass all `9/9` Pillar 1 integrity and anti-leakage guards. In particular, `hist_yes_bid` and `hist_yes_ask` are explicitly dropped upon load (`research/eda_common.py`) so historical calibration analysis never confuses sparse quoted/candlestick bid-ask fields with true L2 execution depth (deferred to Pillar 2 / Week 6).

### Four Key Sampling & Measurement Caveats

1. **Polymarket `category` Nulls Mapped via `fee_type` & Politics Dominance**: Because Polymarket Gamma metadata leaves `category` null on historical markets, canonical categories are derived deterministically from `fee_type` (`politics_fees`, `sports_fees*`, `economics_fees`, etc.). The resulting Polymarket sample is heavily concentrated in `politics` (`N=241/320` = `75.3%`, `G=188`), with `sports` (`N=35`, `G=27`) as the only other powered raw category and `7` sparse categories (`crypto, culture, economics, finance, other, tech, weather`) collapsed into `other_categories` (`N=44`, `G=33`).
2. **Polymarket Trade-History Truncation (`17.8%`, `57/320` Markets)**: Polymarket's `/v2/trades` pagination hit the backfill truncation cap on `57` markets (`17.8%`), concentrated in `high_vol` (`30.8%`, `33` markets) and `<1d` (`29.5%`), right-censoring `vol_usd_le_t`. Kalshi exhibits `0.0%` truncation. Section 3(b) explicitly reports non-truncated sensitivity checks.
3. **Kalshi Macro (`economics`) Severe Event Clustering (`G=17`)**: Kalshi `economics` contains `N=108` multi-bracket contracts spanning only `G=17` independent release events (`N/G = 6.35`, classified `low_power` — below the `G >= 20` GLM threshold). Within-event bracket outcomes are strongly correlated, so i.i.d. tests (Spiegelhalter `z`) materially understate uncertainty compared to event-level cluster-bootstrap intervals.
4. **Near-Absence of `is_yes_no = False` Contracts (`N=2` Polymarket / `N=0` Kalshi)**: Symmetric non-YES/NO contracts (`symmetric_non_yes_no`) comprise only `N=2` (`G=2`) on Polymarket and `N=0` (`G=0`) on Kalshi (`insufficient`). Consequently, `historical_v1` cannot directly estimate an `is_yes_no` intercept contrast; Section 3(c) supplements this audit with venue-specific structural subclasses and a specular tail YES/NO symmetry test.

## 2. Polymarket vs. Kalshi — Calibration vs. Sharpness Decomposition

### Venue-Level Scoring Rules, Calibration Diagnostics & Exploratory FLB Slope

| Venue | `N` (`G`) | Brier Score [95% CI] | BSS | Log-Loss nats [95% CI] | ECE Unif [95% CI] | ECE Quant [95% CI] | MCE / RMSCE (Unif) | Spiegelhalter `z` (`p`) | Exploratory `α` (`p₀`) | Exploratory `β` (`p₁`) |
|:---|---:|:---|---:|:---|:---|:---|---:|:---|:---|:---|
| **Polymarket** | 320 (248) | 0.0586 [0.0392, 0.0797] | 0.7575 | 0.2054 [0.1518, 0.2659] | 0.0449 [0.0345, 0.0765] | 0.0329 [0.0242, 0.0649] | 0.2509 / 0.0737 | -2.034 (p=0.0419) | +0.0308 (p=0.8718) | 1.2946 (p₁=0.0876) |
| **Kalshi** | 350 (239) | 0.2182 [0.1904, 0.2437] | 0.1271 | 0.6167 [0.5475, 0.6798] | 0.0719 [0.0544, 0.1407] | 0.0731 [0.0591, 0.1464] | 0.1914 / 0.1044 | +3.655 (p=0.0003) | -0.1339 (p=0.4305) | 0.6831 (p₁=0.0035) |

### Murphy (1973) Brier Decomposition (`Brier = REL - RES + UNC + WBR`)

| Venue | Strategy | Brier | Reliability (`REL`) | Resolution (`RES`) | Uncertainty (`UNC`) | Within-Bin Residual (`WBR`) | Non-Empty Bins | `RES / UNC` |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| **Polymarket** | `uniform` (10-bin) | 0.058635 | 0.005433 | 0.187388 | 0.241787 | -0.001197 | 10 | 77.5% |
| **Polymarket** | `exact` | 0.058635 | 0.043271 | 0.226423 | 0.241787 | +0.000000 | 207 | 93.6% |
| **Kalshi** | `uniform` (10-bin) | 0.218225 | 0.010895 | 0.042769 | 0.249992 | +0.000107 | 10 | 17.1% |
| **Kalshi** | `exact` | 0.218225 | 0.084239 | 0.116005 | 0.249992 | +0.000000 | 143 | 46.4% |

### Market-Implied Probability (`p_mkt`) Distribution Across Uniform Deciles

| Uniform Decile | Polymarket `N` (Share) | Polymarket `ō - p̄` | Kalshi `N` (Share) | Kalshi `ō - p̄` |
|:---|---:|---:|---:|---:|
| `[0.0, 0.1)` | 138 (43.1%) | -0.0219 | 14 (4.0%) | -0.0450 |
| `[0.1, 0.2)` | 20 (6.2%) | +0.0046 | 25 (7.1%) | +0.0830 |
| `[0.2, 0.3)` | 15 (4.7%) | -0.1239 | 27 (7.7%) | +0.1185 |
| `[0.3, 0.4)` | 15 (4.7%) | -0.0880 | 44 (12.6%) | +0.0293 |
| `[0.4, 0.5)` | 5 (1.6%) | +0.1562 | 63 (18.0%) | +0.0087 |
| `[0.5, 0.6)` | 7 (2.2%) | +0.1729 | 47 (13.4%) | -0.0049 |
| `[0.6, 0.7)` | 8 (2.5%) | -0.1600 | 39 (11.1%) | -0.1819 |
| `[0.7, 0.8)` | 12 (3.8%) | +0.2509 | 34 (9.7%) | -0.1909 |
| `[0.8, 0.9)` | 11 (3.4%) | -0.0277 | 18 (5.1%) | -0.1914 |
| `[0.9, 1.0]` | 89 (27.8%) | +0.0169 | 39 (11.1%) | -0.0042 |

### Why Raw Brier Scores Must Not Be Compared Without Resolution (`RES`)

Comparing raw Brier Scores directly (`0.0586` on Polymarket vs. `0.2182` on Kalshi — a `3.72x` gap) is **methodologically invalid** without inspecting Murphy's Resolution (`RES`) and the underlying `p_mkt` histogram:

- **Sharpness / Resolution dominates the Brier gap**: Polymarket's uniform `RES` (`0.1874`, capturing `77.5%` of base-rate `UNC = 0.2418`) is `4.38x` higher than Kalshi's (`0.0428`, `17.1%` of `UNC = 0.2500`).
- **Opposite `p_mkt` shapes**: Polymarket's sample is strongly U-shaped — `227/320` (`70.9%`) of contracts lie in the extreme deciles `[0.0, 0.1)` (`138`) or `[0.9, 1.0]` (`89`), with only `35` (`10.9%`) in the uncertain center `[0.3, 0.7)`. Kalshi is bell-shaped — only `53/350` (`15.1%`) sit in the extreme deciles, while `193` (`55.1%`) sit in `[0.3, 0.7)` (inherently close to coin-flip uncertainty).
- **Pure miscalibration (`REL`) & opposite slope signs**: Uniform `REL` is `2.01x` higher on Kalshi (`0.0109` vs. `0.0054`), and uniform ECE is `0.0719` vs. `0.0449`. More importantly, the two venues miscalibrate in **opposite directions**: Polymarket shows mild under-confidence / classic FLB (`β = 1.2946`, `p₁ = 0.0876`), whereas Kalshi shows statistically significant over-confidence / inverse-FLB (`β = 0.6831`, `p₁ = 0.0035`), driven by sharp overpricing of `p_mkt in [0.60, 0.90)`.

![Figure 1: Polymarket vs. Kalshi Reliability Curves and Market Probability Distributions](figures/fig01_reliability_venue_comparison.png)

## 3. Stratified Empirical Analysis (4 Dimensions)

All stratified tables share a common cluster-aware reporting discipline: power status is classified as `ok` (`N >= 30` and `G >= 20`), `low_power` (`15 <= N < 30` or `10 <= G < 20`), or `insufficient` (`N < 15` or `G < 10`, where bootstrap CIs and scoring rules are suppressed with `—`). Exploratory logit FLB parameters `(α, β)` are estimated strictly when `G >= 20` using cluster-robust standard errors grouped by `event_id` (`p₀` tests `H₀: α = 0`; `p₁` tests `H₀: β = 1`).

### 3(a). Canonical Category

#### Polymarket — By Canonical Category

| Stratum | `N` | `G` | Power | `ō - p̄` [95% CI] | Brier | ECE (`Unif / Quant`) | `α` (`p₀`) | `β` (`p₁`) |
|:---|---:|---:|:---|:---|---:|:---|:---|:---|
| `politics` | 241 | 188 | `ok` | -0.0112 [-0.0314, +0.0092] | 0.0534 | 0.0527 / 0.0294 | -0.1704 (p=0.3995) | 1.3220 (p₁=0.1107) |
| `sports` | 35 | 27 | `ok` | -0.0046 [-0.0932, +0.0887] | 0.0932 | 0.0871 / 0.0772 | +0.5113 (p=0.4566) | 2.4352 (p₁=0.1239) |
| `other_categories` (collapsed) | 44 | 33 | `ok` | +0.0378 [-0.0250, +0.1159] | 0.0600 | 0.0571 / 0.0511 | +1.1675 (p=0.1997) | 1.3226 (p₁=0.4139) |
| `crypto` (raw sub-cat) | 5 | 5 | `insufficient` | -0.0339 [—] | — | — | — | — |
| `culture` (raw sub-cat) | 10 | 2 | `insufficient` | -0.0261 [—] | — | — | — | — |
| `economics` (raw sub-cat) | 8 | 6 | `insufficient` | +0.2057 [—] | — | — | — | — |
| `finance` (raw sub-cat) | 1 | 1 | `insufficient` | -0.0140 [—] | — | — | — | — |
| `other` (raw sub-cat) | 10 | 9 | `insufficient` | -0.0426 [—] | — | — | — | — |
| `tech` (raw sub-cat) | 9 | 9 | `insufficient` | +0.1024 [—] | — | — | — | — |
| `weather` (raw sub-cat) | 1 | 1 | `insufficient` | -0.0335 [—] | — | — | — | — |

#### Kalshi — By Canonical Category

| Stratum | `N` | `G` | Power | `ō - p̄` [95% CI] | Brier | ECE (`Unif / Quant`) | `α` (`p₀`) | `β` (`p₁`) |
|:---|---:|---:|:---|:---|---:|:---|:---|:---|
| `sports` | 151 | 136 | `ok` | -0.0295 [-0.0952, +0.0398] | 0.2460 | 0.0873 / 0.0894 | -0.1009 (p=0.4948) | 0.5267 (p₁=0.0660) |
| `weather` | 78 | 75 | `ok` | -0.0191 [-0.1180, +0.0741] | 0.2086 | 0.1379 / 0.0773 | -0.1517 (p=0.5473) | 0.7517 (p₁=0.1777) |
| `economics` | 108 | 17 | `low_power` | -0.0511 [-0.2391, +0.1459] | 0.1958 | 0.1269 / 0.1056 | — | — |
| `finance` | 13 | 11 | `insufficient` | +0.0396 [—] | — | — | — | — |

**Category findings**:
- **Polymarket**: `politics` (`N=241`, `G=188`) drives the venue profile with low Brier (`0.0534`), tight bias (`-0.0112 [-0.0314, +0.0092]`), and mild classic FLB (`β = 1.3220`, `p₁ = 0.1107`). `sports` (`N=35`, `G=27`) shows a steeper but noisy slope (`β = 2.4352`, `p₁ = 0.1239`), while collapsed `other_categories` (`N=44`, `G=33`) aligns closely (`β = 1.3226`, `p₁ = 0.4139`).
- **Kalshi**: Every powered category shows `β < 1` (`sports`: `β = 0.5267`, `p₁ = 0.0660`, `BSS = 0.0149`; `weather`: `β = 0.7517`, `p₁ = 0.1777`). `economics` (`N=108`, `G=17`, `low_power`) exhibits high uniform ECE (`0.1269`) and Spiegelhalter `z = +2.922`, `p = 0.0035`, but its cluster-bootstrap bias CI `[-0.2391, +0.1459]` spans zero because all `108` brackets cluster into `17` macro events. `finance` (`N=13`, `G=11`) is `insufficient`.

![Figure 2: Stratified FLB Diagnostics by Canonical Category and Contract Structure](figures/fig02_flb_by_category_and_structure.png)

### 3(b). Point-in-Time Volume Tertiles & Truncation Sensitivity

Volume tertiles (`low_vol`, `mid_vol`, `high_vol`) are computed strictly **within venue** on point-in-time `vol_usd_le_t`:
- **Polymarket cutoffs**: `min = $1,110.33`, `q33 = $7,087.74`, `median = $11,161.70`, `q67 = $20,379.24`, `max = $3,044,277.63`.
- **Kalshi cutoffs**: `min = $1,007.21`, `q33 = $3,739.44`, `median = $7,881.98`, `q67 = $17,271.27`, `max = $6,127,191.22`.

#### Polymarket — Within-Venue Volume Tertiles

| Stratum | `N` | `G` | Power | `ō - p̄` [95% CI] | Brier | ECE (`Unif / Quant`) | `α` (`p₀`) | `β` (`p₁`) |
|:---|---:|---:|:---|:---|---:|:---|:---|:---|
| `low_vol` | 107 | 90 | `ok` | +0.0004 [-0.0320, +0.0332] | 0.0289 | 0.0667 / 0.0634 | +0.6817 (p=0.3478) | 3.5671 (p₁=0.0302) |
| `mid_vol` | 106 | 99 | `ok` | +0.0240 [-0.0199, +0.0713] | 0.0709 | 0.0444 / 0.0345 | +0.3804 (p=0.2971) | 1.0331 (p₁=0.8611) |
| `high_vol` | 107 | 86 | `ok` | -0.0352 [-0.0726, +0.0015] | 0.0762 | 0.0996 / 0.0592 | -0.3830 (p=0.1375) | 1.2621 (p₁=0.3684) |

#### Polymarket — Truncation Sensitivity (Excluding `57` Truncated Markets = `17.8%`)

Excluded counts by original tier: `low_vol = 11`, `mid_vol = 13`, `high_vol = 33`.

| Stratum | `N` | `G` | Power | `ō - p̄` [95% CI] | Brier | ECE (`Unif / Quant`) | `α` (`p₀`) | `β` (`p₁`) |
|:---|---:|---:|:---|:---|---:|:---|:---|:---|
| `overall` (non-truncated) | 263 | 217 | `ok` | -0.0003 [-0.0255, +0.0254] | 0.0620 | 0.0490 / 0.0223 | +0.0553 (p=0.7995) | 1.2199 (p₁=0.1954) |
| `low_vol` (orig. tier, non-trunc) | 96 | 84 | `ok` | +0.0033 [-0.0357, +0.0417] | 0.0318 | 0.0671 / 0.0519 | +0.6808 (p=0.3454) | 3.5357 (p₁=0.0353) |
| `mid_vol` (orig. tier, non-trunc) | 93 | 87 | `ok` | +0.0142 [-0.0295, +0.0617] | 0.0702 | 0.0223 / 0.0437 | +0.2152 (p=0.5426) | 0.9961 (p₁=0.9835) |
| `high_vol` (orig. tier, non-trunc) | 74 | 67 | `ok` | -0.0232 [-0.0780, +0.0315] | 0.0911 | 0.0616 / 0.0232 | -0.2456 (p=0.4510) | 1.0442 (p₁=0.8622) |
| `low_vol` (recomp. tertile, non-trunc) | 88 | 76 | `ok` | -0.0043 [-0.0410, +0.0353] | 0.0306 | 0.0712 / 0.0605 | +0.4003 (p=0.5902) | 3.3919 (p₁=0.0367) |
| `mid_vol` (recomp. tertile, non-trunc) | 87 | 82 | `ok` | +0.0313 [-0.0124, +0.0789] | 0.0644 | 0.0419 / 0.0404 | +0.5277 (p=0.1695) | 1.0460 (p₁=0.8368) |
| `high_vol` (recomp. tertile, non-trunc) | 88 | 77 | `ok` | -0.0275 [-0.0772, +0.0221] | 0.0912 | 0.0598 / 0.0275 | -0.2985 (p=0.3305) | 1.0435 (p₁=0.8387) |

#### Kalshi — Within-Venue Volume Tertiles (`0.0%` Truncated)

| Stratum | `N` | `G` | Power | `ō - p̄` [95% CI] | Brier | ECE (`Unif / Quant`) | `α` (`p₀`) | `β` (`p₁`) |
|:---|---:|---:|:---|:---|---:|:---|:---|:---|
| `low_vol` | 117 | 104 | `ok` | +0.0138 [-0.0800, +0.1113] | 0.1929 | 0.0852 / 0.0673 | +0.0676 (p=0.7848) | 0.9619 (p₁=0.8733) |
| `mid_vol` | 116 | 77 | `ok` | -0.0910 [-0.1980, +0.0280] | 0.2289 | 0.1346 / 0.1475 | -0.3756 (p=0.1988) | 0.6551 (p₁=0.0087) |
| `high_vol` | 117 | 91 | `ok` | -0.0171 [-0.0995, +0.0683] | 0.2330 | 0.1170 / 0.1253 | -0.0327 (p=0.8697) | 0.5612 (p₁=0.0097) |

**Volume & truncation findings**:
- **Polymarket liquidity gradient survives truncation**: `low_vol` exhibits strong classic FLB (`β = 3.5671`, `p₁ = 0.0302`, Spiegelhalter `z = -2.65`, `p = 0.0082`) that persists virtually unchanged after dropping truncated rows (orig. tier `β = 3.5357`, `p₁ = 0.0353`; recomp. tertile `β = 3.3919`, `p₁ = 0.0367`). By contrast, `mid_vol` (`β = 1.0331`, `p₁ = 0.8611`) and non-truncated `high_vol` (`β = 1.0442`, `p₁ = 0.8622` vs. full `β = 1.2621`, `p₁ = 0.3684`) are close to calibrated (`β ≈ 1.0`).
- **Kalshi shows the inverted univariate volume pattern (confounded by category)**: `low_vol` is well calibrated (`β = 0.9619`, `p₁ = 0.8733`, Spiegelhalter `z = +0.42`, `p = 0.6746`), whereas `mid_vol` (`β = 0.6551`, `p₁ = 0.0087`) and `high_vol` (`β = 0.5612`, `p₁ = 0.0097`) display pronounced over-confidence. As Section 4 demonstrates, this reflects category composition (`weather` dominates `low_vol`; `sports` and `economics` dominate `mid_vol` and `high_vol`), not a pure liquidity effect.

![Figure 3: Stratified FLB Diagnostics by Volume Tertile and Time-to-Resolution](figures/fig03_flb_by_volume_and_tau.png)

### 3(c). Contract Type, Structural Subclass & Tail YES/NO Asymmetry

#### `is_yes_no` Audit & Venue-Specific Structural Subclasses

| Stratum | `N` | `G` | Power | `ō - p̄` [95% CI] | Brier | ECE (`Unif / Quant`) | `α` (`p₀`) | `β` (`p₁`) |
|:---|---:|---:|:---|:---|---:|:---|:---|:---|
| Polymarket — `yes_no` (`is_yes_no=True`) | 318 | 246 | `ok` | -0.0045 [-0.0246, +0.0177] | 0.0584 | 0.0445 / 0.0312 | +0.0145 (p=0.9396) | 1.2861 (p₁=0.0919) |
| Polymarket — `symmetric_non_yes_no` (`is_yes_no=False`) | 2 | 2 | `insufficient` | +0.1175 [—] | — | — | — | — |
| Polymarket — `neg_risk_bracket` | 274 | 214 | `ok` | -0.0058 [-0.0287, +0.0178] | 0.0627 | 0.0504 / 0.0304 | -0.0242 (p=0.9020) | 1.3015 (p₁=0.1003) |
| Polymarket — `standalone_binary` | 46 | 34 | `ok` | +0.0085 [-0.0347, +0.0727] | 0.0342 | 0.0477 / 0.0740 | +0.7544 (p=0.1778) | 1.4382 (p₁=0.4265) |
| Kalshi — `yes_no` (`is_yes_no=True`) | 350 | 239 | `ok` | -0.0313 [-0.1000, +0.0391] | 0.2182 | 0.0719 / 0.0731 | -0.1339 (p=0.4305) | 0.6831 (p₁=0.0035) |
| Kalshi — `symmetric_non_yes_no` (`is_yes_no=False`) | 0 | 0 | `insufficient` | — | — | — | — | — |
| Kalshi — `sports_head_to_head` | 150 | 135 | `ok` | -0.0267 [-0.0954, +0.0417] | 0.2463 | 0.0909 / 0.0864 | -0.0880 (p=0.5522) | 0.5205 (p₁=0.0617) |
| Kalshi — `threshold_or_bracket` | 200 | 104 | `ok` | -0.0347 [-0.1447, +0.0791] | 0.1972 | 0.1091 / 0.0930 | -0.1743 (p=0.5705) | 0.7254 (p₁=0.0276) |

Polymarket `neg_risk` metadata audit: `true = 274` (`85.6%`), `false = 46`, `null = 0`. Both Polymarket subclasses have `β > 1` (`neg_risk_bracket`: `β = 1.3015`, `p₁ = 0.1003`; `standalone_binary`: `β = 1.4382`, `p₁ = 0.4265`). On Kalshi, both `sports_head_to_head` (`β = 0.5205`, `p₁ = 0.0617`, `BSS = 0.0142`) and `threshold_or_bracket` (`β = 0.7254`, `p₁ = 0.0276`, `BSS = 0.2112`) exhibit `β < 1`, confirming that Kalshi's over-confidence is not confined solely to multi-bracket macro contracts.

#### Probability Zones & Specular Tail YES/NO Symmetry Audit

| Venue | Zone | `N` | `G` | Power | `ō - p̄` [95% CI] | Brier | ECE (`Unif / Quant`) | Spiegelhalter `z` (`p`) |
|:---|:---|---:|---:|:---|:---|---:|:---|:---|
| **Polymarket** | Longshot YES `[0.01, 0.20)` | 158 | 140 | `ok` | -0.0185 [-0.0421, +0.0072] | 0.0281 | 0.0197 / 0.0287 | -1.24 (p=0.2154) |
| **Polymarket** | Mid-Low `[0.20, 0.50)` | 35 | 33 | `ok` | -0.0685 [-0.1879, +0.0730] | 0.1762 | 0.1132 / 0.1275 | -1.35 (p=0.1774) |
| **Polymarket** | Mid-High `[0.50, 0.80)` | 27 | 27 | `low_power` | +0.1089 [-0.0420, +0.2442] | 0.1708 | 0.1089 / 0.1512 | -1.33 (p=0.1839) |
| **Polymarket** | Favorite YES `[0.80, 0.99]` | 100 | 99 | `ok` | +0.0120 [-0.0280, +0.0446] | 0.0355 | 0.0181 / 0.0321 | -0.66 (p=0.5114) |
| **Kalshi** | Longshot YES `[0.01, 0.20)` | 39 | 29 | `ok` | +0.0371 [-0.0958, +0.2022] | 0.1216 | 0.0371 / 0.0747 | +0.61 (p=0.5425) |
| **Kalshi** | Mid-Low `[0.20, 0.50)` | 134 | 122 | `ok` | +0.0376 [-0.0509, +0.1227] | 0.2461 | 0.0376 / 0.1125 | +1.52 (p=0.1291) |
| **Kalshi** | Mid-High `[0.50, 0.80)` | 120 | 101 | `ok` | -0.1151 [-0.2249, -0.0055] | 0.2684 | 0.1151 / 0.1422 | +3.39 (p=0.0007) |
| **Kalshi** | Favorite YES `[0.80, 0.99]` | 57 | 33 | `ok` | -0.0633 [-0.1931, +0.0451] | 0.1132 | 0.0633 / 0.0916 | +1.65 (p=0.0999) |

| Venue | Longshot Gap `Δ_L` (`<0.20`) | Favorite Gap `Δ_F` (`>=0.80`) | Asymmetry `Δ_L + Δ_F` [95% CI] | FLB Slope Proxy `Δ_F - Δ_L` [95% CI] | Diagnosis |
|:---|---:|---:|:---|:---|:---|
| **Polymarket** | -0.0185 | +0.0120 | -0.0065 [-0.0430, +0.0275] | +0.0305 [-0.0257, +0.0788] | `consistent_with_yes_no_symmetry` |
| **Kalshi** | +0.0371 | -0.0633 | -0.0263 [-0.2151, +0.1776] | -0.1004 [-0.2968, +0.0763] | `consistent_with_yes_no_symmetry` |

#### Intermediate-High Tail Driver Audit (`p_mkt in [0.60, 0.90)`)

| Venue | Slice | `N` | `G` | Power | Tail Weight | `ō - p̄` [95% CI] | Bias Contribution | Share of Interval Bias |
|:---|:---|---:|---:|:---|---:|:---|---:|---:|
| **Polymarket** | **Overall `[0.60, 0.90)`** | 31 | 31 | `ok` | 100.0% | +0.0460 [-0.0924, +0.1734] | +0.0460 | 100.0% |
| Polymarket | `non_politics` | 5 | 5 | `insufficient` | 16.1% | +0.2542 [—] | +0.0410 | 89.1% |
| Polymarket | `politics` | 26 | 26 | `low_power` | 83.9% | +0.0060 [-0.1529, +0.1523] | +0.0050 | 10.9% |
| **Kalshi** | **Overall `[0.60, 0.90)`** | 91 | 68 | `ok` | 100.0% | -0.1871 [-0.3100, -0.0594] | -0.1871 | 100.0% |
| Kalshi | `economics` | 35 | 12 | `low_power` | 38.5% | -0.2637 [-0.4902, +0.0205] | -0.1014 | 54.2% |
| Kalshi | `sports` | 45 | 45 | `ok` | 49.5% | -0.1180 [-0.2667, +0.0218] | -0.0584 | 31.2% |
| Kalshi | `weather` | 11 | 11 | `insufficient` | 12.1% | -0.2264 [—] | -0.0274 | 14.6% |

**Tail symmetry & `[0.60, 0.90)` driver findings**:
- **Extreme tails (`<0.20` vs. `>=0.80`) are consistent with YES/NO symmetry**: On both venues, the cluster-bootstrap 95% CI for `Δ_L + Δ_F` straddles zero (Polymarket `-0.0065 [-0.0430, +0.0275]`; Kalshi `-0.0263 [-0.2151, +0.1776]`), providing no evidence of a uniform YES-optimism intercept across the extreme tails.
- **Kalshi's `[0.60, 0.90)` overpricing anomaly**: Kalshi exhibits a pronounced negative bias in `[0.60, 0.90)` (`N=91`, `G=68`, `ō - p̄ = -0.1871 [-0.3100, -0.0594]`, Spiegelhalter `z = +4.31`, `p < 0.0001`). `economics` contributes `54.2%` of this gap (`N=35`, `G=12`, `low_power`, `ō - p̄ = -0.2637`), followed by `sports` (`31.2%`, `N=45`, `G=45`, `ō - p̄ = -0.1180`) and `weather` (`14.6%`, `N=11`, `insufficient`). Polymarket shows no corresponding anomaly in `[0.60, 0.90)` (`N=31`, `ō - p̄ = +0.0460 [-0.0924, +0.1734]`).

![Figure 4: Specular Tail YES/NO Asymmetry and Intermediate-High Tail Driver Decomposition](figures/fig04_tail_asymmetry_yes_no.png)

### 3(d). Time-to-Resolution (`tau`)

#### Polymarket — By Time-to-Resolution Bucket

| Stratum | `N` | `G` | Power | `ō - p̄` [95% CI] | Brier | ECE (`Unif / Quant`) | `α` (`p₀`) | `β` (`p₁`) |
|:---|---:|---:|:---|:---|---:|:---|:---|:---|
| `<1d` | 78 | 72 | `ok` | -0.0175 [-0.0710, +0.0428] | 0.0707 | 0.0426 / 0.0256 | -0.2234 (p=0.6006) | 1.0863 (p₁=0.7054) |
| `1-3d` | 56 | 54 | `ok` | -0.0383 [-0.0963, +0.0206] | 0.0550 | 0.0812 / 0.0526 | -0.5713 (p=0.3667) | 1.2650 (p₁=0.3748) |
| `3-7d` | 58 | 55 | `ok` | +0.0333 [-0.0193, +0.0904] | 0.0490 | 0.0419 / 0.0445 | +0.8772 (p=0.0923) | 1.3128 (p₁=0.3108) |
| `7-30d` | 63 | 61 | `ok` | +0.0154 [-0.0543, +0.0819] | 0.0779 | 0.0191 / 0.0229 | +0.1858 (p=0.7105) | 1.1989 (p₁=0.3821) |
| `>30d` | 65 | 63 | `ok` | -0.0088 [-0.0564, +0.0402] | 0.0372 | 0.0659 / 0.0648 | +0.6236 (p=0.4688) | 4.0863 (p₁=0.0634) |

#### Kalshi — By Time-to-Resolution Bucket (Including Collapsed `>=7d`)

| Stratum | `N` | `G` | Power | `ō - p̄` [95% CI] | Brier | ECE (`Unif / Quant`) | `α` (`p₀`) | `β` (`p₁`) |
|:---|---:|---:|:---|:---|---:|:---|:---|:---|
| `<1d` | 131 | 117 | `ok` | -0.0330 [-0.1223, +0.0547] | 0.2192 | 0.0861 / 0.0842 | -0.1289 (p=0.5394) | 0.6673 (p₁=0.0263) |
| `1-3d` | 123 | 103 | `ok` | -0.0563 [-0.1500, +0.0427] | 0.2351 | 0.1210 / 0.1438 | -0.2643 (p=0.2281) | 0.5852 (p₁=0.0081) |
| `3-7d` | 59 | 43 | `ok` | +0.0157 [-0.1270, +0.1520] | 0.2150 | 0.0914 / 0.0852 | +0.0830 (p=0.8123) | 0.7417 (p₁=0.2882) |
| `7-30d` | 23 | 16 | `low_power` | -0.1257 [-0.2898, +0.0564] | 0.1788 | 0.2074 / 0.1496 | — | — |
| `>30d` | 14 | 10 | `insufficient` | +0.1625 [—] | — | — | — | — |
| `>=7d` (collapsed) | 37 | 21 | `ok` | -0.0166 [-0.1562, +0.1295] | 0.1641 | 0.0958 / 0.1582 | -0.0723 (p=0.8781) | 0.8648 (p₁=0.5413) |

**Horizon (`tau`) findings** (see also right panels of Figure 3 above):
- **Polymarket**: Short and medium horizons (`<1d` through `7-30d`) exhibit moderate slopes (`β` ranging from `1.0863` to `1.3128`, all `p₁ >= 0.3108`), whereas `>30d` (`N=65`, `G=63`) displays sharp apparent under-confidence (`β = 4.0863`, `p₁ = 0.0634`, Spiegelhalter `z = -2.22`, `p = 0.0261`).
- **Kalshi**: Over-confidence is concentrated at short horizons — `<1d` (`β = 0.6673`, `p₁ = 0.0263`) and `1-3d` (`β = 0.5852`, `p₁ = 0.0081`) — and attenuates toward unity at longer horizons (`3-7d`: `β = 0.7417`, `p₁ = 0.2882`; collapsed `>=7d` `N=37`, `G=21`: `β = 0.8648`, `p₁ = 0.5413`). Raw `7-30d` (`G=16`, `low_power`) and `>30d` (`N=14`, `insufficient`) are too sparse for separate GLM inference.

## 4. Statistical Sanity & Confounding Audit

Univariate stratified diagnostics (Section 3) cannot be interpreted causally because liquidity (`vol_usd_le_t`), horizon (`tau_days`), contract extremeness (`|p_mkt - 0.5|`), and category co-vary strongly within each venue.

### Continuous Covariate Rank Correlations (Spearman `ρ`)

| Covariate Pair | Polymarket `N` | Polymarket `ρ` (`p`) | Kalshi `N` | Kalshi `ρ` (`p`) |
|:---|---:|:---|---:|:---|
| `vol_usd_le_t` vs. `tau_days` | 320 | -0.1875 (p=0.0007) | 350 | -0.0580 (p=0.2789) |
| `vol_usd_le_t` vs. `|p_mkt - 0.5|` | 320 | -0.1732 (p=0.0019) | 350 | -0.0210 (p=0.6955) |
| `tau_days` vs. `|p_mkt - 0.5|` | 320 | -0.1367 (p=0.0144) | 350 | +0.0807 (p=0.1317) |

- **Polymarket**: All three pairwise rank correlations are negative and nominally significant (`vol` vs. `tau`: `ρ = -0.1875`, `p = 0.0007`; `vol` vs. `|p - 0.5|`: `ρ = -0.1732`, `p = 0.0019`; `tau` vs. `|p - 0.5|`: `ρ = -0.1367`, `p = 0.0144`). Higher-volume snapshots occur closer to resolution and closer to `0.50` (lower-volume snapshots carry more extreme prices), while longer-horizon snapshots also sit closer to `0.50` (shorter-horizon snapshots carry more extreme prices as resolution approaches).
- **Kalshi**: Continuous rank correlations are weak (`max |ρ| = 0.081`, all `p >= 0.1317`), masking strong **categorical confounding** visible in the cross-tabulations below.

### Principal Cross-Tabulations (Category × Volume Tier and Category × Horizon)

#### Kalshi — Canonical Category × Volume Tier

| Canonical Category | `low_vol` | `mid_vol` | `high_vol` | Row Total |
|:---| ---: | ---: | ---: |---:|
| `economics` | 24 | 49 | 35 | 108 |
| `finance` | 9 | 4 | 0 | 13 |
| `sports` | 25 | 46 | 80 | 151 |
| `weather` | 59 | 17 | 2 | 78 |
| **Total** | 117 | 116 | 117 | **350** |

#### Kalshi — Canonical Category × Collapsed Horizon (`tau`)

| Canonical Category | `<1d` | `1-3d` | `3-7d` | `>=7d` | Row Total |
|:---| ---: | ---: | ---: | ---: |---:|
| `economics` | 26 | 30 | 25 | 27 | 108 |
| `finance` | 8 | 3 | 0 | 2 | 13 |
| `sports` | 63 | 46 | 34 | 8 | 151 |
| `weather` | 34 | 44 | 0 | 0 | 78 |
| **Total** | 131 | 123 | 59 | 37 | **350** |

#### Polymarket — Canonical Category × Volume Tier

| Canonical Category | `low_vol` | `mid_vol` | `high_vol` | Row Total |
|:---| ---: | ---: | ---: |---:|
| `crypto` | 2 | 1 | 2 | 5 |
| `culture` | 8 | 1 | 1 | 10 |
| `economics` | 4 | 2 | 2 | 8 |
| `finance` | 0 | 1 | 0 | 1 |
| `other` | 4 | 0 | 6 | 10 |
| `politics` | 72 | 94 | 75 | 241 |
| `sports` | 13 | 3 | 19 | 35 |
| `tech` | 3 | 4 | 2 | 9 |
| `weather` | 1 | 0 | 0 | 1 |
| **Total** | 107 | 106 | 107 | **320** |

#### Polymarket — Canonical Category × Collapsed Horizon (`tau`)

| Canonical Category | `<1d` | `1-3d` | `3-7d` | `>=7d` | Row Total |
|:---| ---: | ---: | ---: | ---: |---:|
| `crypto` | 0 | 1 | 1 | 3 | 5 |
| `culture` | 4 | 2 | 3 | 1 | 10 |
| `economics` | 2 | 3 | 2 | 1 | 8 |
| `finance` | 0 | 0 | 0 | 1 | 1 |
| `other` | 0 | 2 | 0 | 8 | 10 |
| `politics` | 67 | 39 | 47 | 88 | 241 |
| `sports` | 5 | 6 | 4 | 20 | 35 |
| `tech` | 0 | 3 | 1 | 5 | 9 |
| `weather` | 0 | 0 | 0 | 1 | 1 |
| **Total** | 78 | 56 | 58 | 128 | **320** |

**Key confounding takeaways**:
- On **Kalshi**, `weather` places `59/78` (`75.6%`) of its rows in `low_vol` (only `2` in `high_vol`) and `78/78` (`100.0%`) in `<=3d` (`0` markets `>=3d`). Conversely, `sports` places `80/151` (`53.0%`) in `high_vol`, and `economics` places `84/108` (`77.8%`) in `mid_vol`/`high_vol` while supplying `27/37` (`73.0%`) of all Kalshi `>=7d` markets. Univariate Kalshi volume and horizon slices therefore mix category effects with liquidity/horizon effects.
- On **Polymarket**, `politics` dominates every volume tertile and horizon bucket, so venue-wide Polymarket patterns largely reflect political `neg_risk` markets rather than non-political categories.

### Multiple Comparisons & Exploratory In-Sample Disclaimer

- **Unadjusted multiple testing**: Across both venues, this EDA evaluates `50` powered/low-power strata, `35` exploratory logit FLB regressions, and `50` Spiegelhalter `z`-tests without family-wise (Bonferroni) or FDR adjustment. Individual nominal `p < 0.05` signals must be treated as **hypothesis-generating**, not confirmatory.
- **In-sample exploratory GLMs only**: Every Binomial logit fit (`logit(y) = α + β · logit(p_mkt)`) is strictly **in-sample** (`exploratory_in_sample = True`). No parameters are tuned, selected, or backtested here, and `experiments_log.csv` remains untouched at its 2 `stage='baseline'` rows (`count_dsr_trials() == 0`), preserving zero selection-bias inflation for the Week 13 Deflated Sharpe Ratio.

## 5. Concrete Design Implications for Weeks 7–9 Modeling

These empirical diagnostics directly govern the specification, priors, pooling hierarchy, and validation protocol of the Weeks 7–9 frequentist baselines and hierarchical Bayesian calibration model:

$$
\text{logit}(p^*_i) = \alpha_{c(i)} \cdot I_{\text{YES/NO}, i} + \beta_{c(i)} \cdot \text{logit}(p_{\text{mkt}, i}) + \gamma_{c(i)} \cdot \log(1 + \tau_i) + \delta \cdot \log(1 + \text{vol}_i)
$$

1. **Strict Venue Separation (Never Pool Polymarket and Kalshi)**:
   Polymarket (`β = 1.2946`, `p₁ = 0.0876`, uniform `RES = 0.1874`) and Kalshi (`β = 0.6831`, `p₁ = 0.0035`, uniform `RES = 0.0428`) occupy opposite calibration regimes, distinct `p_mkt` sharpness profiles, disjoint category mixtures, and different volume units (`usd` taker trades vs. `contracts_notional`). Fitting a pooled model would cancel opposite-signed calibration slopes and distort uncertainty. Weeks 7–9 must estimate **independent per-venue models** (`M_polymarket`, `M_kalshi`).
2. **Data-Informed Weakly Informative Priors & Feature Parameterization**:
   - **`α_c · I_YES_NO` (YES/NO intercept)**: Because global `α` is indistinguishable from zero on both venues (Polymarket `α = +0.0308`, `p₀ = 0.8718`; Kalshi `α = -0.1339`, `p₀ = 0.4305`) and extreme-tail symmetry holds (`Δ_L + Δ_F` 95% CI includes `0`), center the hyperprior tightly at zero (`μ_α ~ Normal(0, 0.25)`, `σ_α ~ HalfNormal(0.25)`). Because `I_YES_NO = 0` occurs in only `2` Polymarket and `0` Kalshi rows on `historical_v1`, `I_YES_NO` is nearly collinear with the constant intercept; retain it for structural compatibility with future symmetric sports feeds, and test structural subclass indicators (`neg_risk_bracket` vs. `standalone_binary`; `sports_head_to_head` vs. `threshold_or_bracket`) in Week 8 ablations.
   - **`β_c · logit(p_mkt)` (FLB / sharpness slope)**: Anchor the venue hyperprior at the calibrated null `μ_β ~ Normal(1.0, 0.35)` with category dispersion `σ_β ~ HalfNormal(0.30)`. This weakly informative prior shrinks noisy strata toward perfect calibration (`β = 1`) while remaining wide enough to accommodate both Polymarket's `β > 1` (venue `1.2946`) and Kalshi's `β < 1` (venue `0.6831`).
   - **`γ_c · log(1 + τ)` (horizon effect)**: Center `μ_γ ~ Normal(0, 0.15)` and `σ_γ ~ HalfNormal(0.15)` on within-venue standardized `log(1 + tau_days)`. Because calibration *slopes* shift across horizons (Polymarket `>30d`; Kalshi `<1d`–`1-3d` vs. `>=7d`), evaluate a slope-horizon interaction `log(1 + τ) · logit(p_mkt)` as a controlled Week 8 ablation.
   - **`δ · log(1 + vol)` (liquidity effect + truncation guard)**: Standardize `log(1 + vol_usd_le_t)` strictly within venue with `δ ~ Normal(0, 0.15)`. Joint multivariate estimation with category intercepts/slopes is mandatory so `δ` does not absorb Kalshi's `weather`/`sports`/`economics` volume confounding. On Polymarket, include a truncation-sensitivity check (or `I_truncated` indicator) to verify posterior robustness against the `17.8%` right-censored trade histories.
3. **Hierarchical Partial Pooling for Small & Low-Power Categories**:
   `7/9` raw Polymarket categories (`N <= 10`, `G <= 9`) and Kalshi `finance` (`N=13`, `G=11`) cannot support unpooled MLE estimation, while Kalshi `economics` has only `G=17` independent clusters (`N/G = 6.35`). Non-centered hierarchical parameterization (`θ_c = μ_θ + σ_θ · z_c`, `z_c ~ Normal(0, 1)`) will borrow strength smoothly from the venue hyper-distribution for sparse categories while letting data-rich categories (`politics`, `sports`, `weather`) express genuine heterogeneity — avoiding both severe overfitting and arbitrary manual collapsing.
4. **Mandatory Event-Clustered Purged Walk-Forward Cross-Validation**:
   High within-event clustering (overall `N/G = 1.29` Polymarket, `1.46` Kalshi; peaking at `N/G = 6.35` on Kalshi `economics` with only `G=17` macro releases) makes random or market-level CV invalid due to cross-bracket leakage. Weeks 7–9 evaluation must enforce: (i) **event-level grouping** on normalized `event_id` so multi-bracket releases never split across train/test, (ii) **temporal walk-forward splits with purging/embargo** across overlapping `[snapshot_ts_utc, end_time_utc]` windows so unresolved labels never leak backward, and (iii) **cluster-bootstrap OOS scoring** (Brier, Log-Loss, ECE) with explicit low-cluster caution on Kalshi Macro (`G=17` leaves only a handful of macro events per fold).
5. **Bridge to Week 6 (L2 Microstructure) & Execution-Aware Sizing**:
   All miscalibration signals documented here are **gross of execution friction** (`hist_yes_bid`/`hist_yes_ask` excluded under Pillar 1). Notably, the sharpest apparent Polymarket FLB resides in `low_vol` markets where spreads and taker slippage are likely widest, while Kalshi's `[0.60, 0.90)` overpricing is heavily driven by macro releases with concentrated event risk. Week 6 will audit the first month of live L2 orderbook snapshots to quantify spreads, depth, and counterfactual Nov 2026 taker fees before translating any calibrated probability edge into Bayesian Kelly position sizes.
