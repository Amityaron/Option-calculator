<div align="center">

# Quantitative Finance Research Lab

### Options analytics · Volatility Harvesting · Historical downside risk

A public collection of interactive Python/Streamlit research tools for studying option premiums, cash-secured put ladders, leveraged portfolio growth and the historical probability of adverse price movements.

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive_Apps-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Yahoo Finance](https://img.shields.io/badge/Market_Data-Yahoo_Finance-6001D2?style=flat-square)](https://finance.yahoo.com/)
[![Plotly](https://img.shields.io/badge/Plotly-Visual_Analytics-3F4F75?style=flat-square&logo=plotly)](https://plotly.com/python/)
[![SciPy](https://img.shields.io/badge/SciPy-Statistical_Computing-8CAAE6?style=flat-square&logo=scipy)](https://scipy.org/)

**[Volatility Harvesting — Live App](https://jk9o3yuvzxwsdsujs3ukly.streamlit.app/)** · **[Options Calculators — Live App](https://option-calculator-kd4ralofl3g2kweswztled.streamlit.app/)** · **[Mathematical Proof](volatility_harvesting_proof.md)**

</div>

---

## Overview

This project explores three complementary quantitative finance questions:

| Research area | Question | Output |
|:--|:--|:--|
| **Volatility Harvesting** | Under which assumptions does a rebalanced leveraged-asset/bond portfolio have higher modeled geometric growth than its unleveraged benchmark? | Historical estimates, winning-region heatmap, optimal allocation, growth and tax scenarios |
| **Options Calculator** | How much premium and collateral are associated with an individual contract or a multi-strike cash-secured put ladder? | Option-chain analytics, premium yields, contract counts, assignment exposure |
| **Drawdown Hit Probability** | How frequently did a historical price path reach a specified downside threshold, and how often did a hypothetical put expire ITM? | Horizon/threshold probability matrix, touch and expiration frequencies, conditional probabilities |

The modules are independent Streamlit applications. They share a quantitative research workflow, rather than a single automated execution pipeline. No brokerage integration or automatic trading is implemented.

> This repository is intended for research and education. Historical frequencies, stylized growth models and annualized premiums are not guaranteed future returns or probabilities.

## Project architecture

```mermaid
flowchart TD
    U["Researcher / Student"] --> V["Volatility Harvesting Lab"]
    U --> O["Options Calculators"]
    U --> D["Drawdown & Put ITM Probability"]
    YF["Yahoo Finance"] -->|"Adjusted daily closes"| V
    YF -->|"Option chains, underlying price, IV"| OC["Market-data options version"]
    YF -->|"Adjusted daily high, low, close"| D
    O --> OC
    O --> M["Standalone manual version"]
    PR["Mathematical proof"] -->|"Log growth, variance, optimal weights"| V
    V --> V2["Growth regions, CAGR, allocation"]
    OC --> O2["Calls / strikes / puts, delta, premium yields"]
    M --> O3["Manual CAGR & put ladder"]
    D --> D2["Drawdown matrix & ITM frequencies"]
    V2 --> R["Interactive tables / charts"]
    O2 --> R
    O3 --> R
    D2 --> R
```

## Contents

- [1. Volatility Harvesting](#1-volatility-harvesting)
- [2. Options Calculator](#2-options-calculator)
- [3. Drawdown Hit Probability](#3-drawdown-hit-probability)
- [4. How the modules complement each other](#4-how-the-modules-complement-each-other)
- [Repository structure](#repository-structure)
- [Installation and usage](#installation-and-usage)
- [Model limitations](#model-limitations)

---

## 1. Volatility Harvesting

**[Launch live research lab](https://jk9o3yuvzxwsdsujs3ukly.streamlit.app/)** | **[Python implementation](Vol_Havresting.py)** | **[Full mathematical derivation](volatility_harvesting_proof.md)**

### 1.1 Research objective

Compare holding an unleveraged base asset $X$ with a constant-weight portfolio consisting of a synthetic leveraged version of $X$ and a second asset (modeled as a constant-rate bond sleeve in the interactive application).

The key idea is that arithmetic mean return is not the same thing as compound growth. Leverage raises exposure to the underlying return but also increases the variance penalty. Combining leverage with a lower-volatility asset changes this relationship.

### 1.2 Compound growth and volatility drag

Given initial wealth $V_0$ and successive simple returns $R_i$:

$$
V_n=V_0\prod_{i=1}^{n}(1+R_i)
$$

When growth factors are positive and the average log return converges, the long-run log-growth rate is

$$
g=\mathbb E[\ln(1+R)],\qquad G=e^g-1
$$

A second-order Taylor approximation gives

$$
\ln(1+R)\approx R-\frac{R^2}{2}
$$

Therefore,

$$
g\approx\mu-\frac{1}{2}(\sigma^2+\mu^2)
$$

For small daily returns, neglecting the square of the daily mean and annualizing the daily moments leads to the approximation used in the project:

$$
\boxed{g_X\approx\mu_X-\frac{\sigma_X^2}{2}}
$$

For example, an asset that rises 20% and then falls 20% turns $100 into $96, despite an arithmetic mean return of 0%.

| Period | Return | Capital |
|:--|--:|--:|
| Initial | — | $100 |
| 1 | +20% | $120 |
| 2 | −20% | $96 |

### 1.3 General mathematical proof: two uncorrelated assets

Let $w_1$ be the allocation to asset $Y$, $w_2$ the allocation to leveraged asset $LX$, and $L$ the leverage multiplier.

$$
w_1+w_2=1,\quad w_1,w_2\geq0
$$

For ideal linear leverage, $R_{LX}=LR_X$. Assuming constant weights each period and zero covariance between $X$ and $Y$:

$$
\mu_P=w_1\mu_Y+Lw_2\mu_X
$$

$$
\sigma_P^2=w_1^2\sigma_Y^2+L^2w_2^2\sigma_X^2
$$

Combining these expressions with the log-growth approximation yields

$$
g_P\approx w_1\mu_Y+Lw_2\mu_X-\frac{w_1^2\sigma_Y^2}{2}-\frac{L^2w_2^2\sigma_X^2}{2}
$$

The modeled portfolio outperforms the base asset when $g_P>g_X$, equivalently

$$
\boxed{(Lw_2-1)\mu_X+w_1\mu_Y>
\frac{L^2w_2^2-1}{2}\sigma_X^2+
\frac{w_1^2}{2}\sigma_Y^2}
$$

This is a theoretical inequality under the stated assumptions and approximation, not an unconditional market result.

#### Special case: 50% bonds + 50% 3× asset

Set $L=3$, $w_1=w_2=0.5$, $\mu_Y=0.05$, and $\sigma_Y=0$:

$$
\boxed{\mu_X+0.05>1.25\sigma_X^2}
$$

Here 5% is the model's annual bond log-rate convention. If 5% is an effective yield instead, use $\ln(1.05)$ as the bond log rate.

### 1.4 Optimal allocation

Substitute $w_1=1-w_2$ into $g_P$. The first derivative is

$$
g_P'(w_2)=L\mu_X-\mu_Y+\sigma_Y^2-w_2(\sigma_Y^2+L^2\sigma_X^2)
$$

The second derivative is

$$
g_P''(w_2)=-\sigma_Y^2-L^2\sigma_X^2
$$

If at least one variance is positive, the function is strictly concave and the constrained global maximizer is

$$
\boxed{
w_2^*=\min\left(1,\max\left(0,
\frac{L\mu_X-\mu_Y+\sigma_Y^2}{L^2\sigma_X^2+\sigma_Y^2}
\right)\right)
}
$$

with

$$
w_1^* = 1 - w_2^*
$$

If both variances are zero, the objective is linear and the best endpoint (or any weight in case of a tie) maximizes modeled growth.

### 1.5 Python research lab — from theory to interactive model

The Streamlit implementation specializes the proof to a constant-rate bond sleeve and includes an annual expense/financing cost $c$ applied to the leveraged allocation. Define $w=w_2$, annualized underlying mean $\mu$, annualized volatility $\sigma$, and annual bond log rate $r$.

$$
\boxed{g_P=(1-w)r+Lw\mu-wc-\frac{(Lw)^2\sigma^2}{2}}
$$

$$
\boxed{(Lw-1)\mu+(1-w)r-wc>\frac{(Lw)^2-1}{2}\sigma^2}
$$

$$
\boxed{
w^*=\min\left(1,\max\left(0,
\frac{L\mu-r-c}{L^2\sigma^2}
\right)\right)
}
$$

The code handles zero volatility as a separate linear-objective case.

#### Historical estimation

The application downloads maximum available adjusted daily close history from Yahoo Finance. It calculates the following statistics for complete 1-month, 6-month, 1-year, 5-year, 10-year, 20-year and 30-year lookback windows. Incomplete windows are explicitly flagged rather than treated as full histories.

| Metric | Calculation |
|:--|:--|
| Daily arithmetic mean | Mean of daily simple returns |
| Annualized arithmetic mean | Daily mean × configurable sessions/year (default 252) |
| Annualized volatility | Daily population SD × square root of sessions/year |
| Annualized variance | Daily population variance × sessions/year |
| Historical CAGR | Price ratio raised to the inverse of elapsed calendar years, minus one |
| Actual period return | Ending adjusted close / starting adjusted close − 1 |
| Annualized log growth | Mean daily log return × sessions/year |

A user can override the historical mean and volatility to test hypothetical parameter combinations without presenting them as forecasts.

<p align="center">
  <img src="assets/vol-historical-statistics.webp" alt="Volatility Harvesting research lab with QQQ historical statistics and available date range" width="100%">
</p>

*Actual application screenshot: QQQ adjusted daily price history available from March 10, 1999 through December 28, 2026; the 30-year period is marked insufficient because a complete window is unavailable.*


#### Portfolio controls and visualizations

- Synchronized leveraged-asset and bond weights (sum to 100%).
- Leverage multiplier from 1× to 5×; effective underlying exposure equals $Lw$.
- Configurable annual bond rate, rate convention, leveraged-fund costs, tax rate, realization fraction, horizon and initial capital.
- **Winning-region heatmap:** horizontal axis = annualized volatility, vertical axis = annualized arithmetic mean; green = modeled portfolio wins, red = base asset wins, gray = equal; selected parameters are marked.
- **Allocation curve:** modeled pre-tax and after-tax CAGR versus $w$ with benchmark lines and the model's optimal weight.
- Comparison table for base asset, selected portfolio, 50/50 portfolio and optimal portfolio, plus CSV export of historical estimates.

<p align="center">
  <img src="assets/vol-portfolio-controls.webp" alt="Ten-year QQQ estimation window with allocation, leverage and bond rate controls" width="100%">
</p>

*Actual application screenshot: QQQ ten-year sample — annual arithmetic mean 20.74%, annualized volatility 23.09%, historical CAGR 19.73%. The selected 50/50 portfolio with 3× leverage has 150% effective exposure to the base asset.*


<p align="center">
  <img src="assets/vol-winning-regions.webp" alt="Before-tax winning regions with QQQ selected parameters and the mathematical break-even curve" width="100%">
</p>

*Actual application screenshot: the green region indicates higher modeled pre-tax log growth for the selected portfolio, the pink region indicates higher modeled growth for the base asset, and the black curve is the break-even boundary. The QQQ sample marker lies in the green region for these settings. This is a model comparison, not a realized strategy backtest.*


```mermaid
flowchart LR
    A["Adjusted daily close"] --> B["Daily returns"]
    B --> C["Estimate annual mean and volatility"]
    C --> D["Select weights, leverage, bond rate, costs"]
    D --> E["Model log growth"]
    E --> F["Winning-region heatmap"]
    E --> G["Optimal-weight curve"]
    E --> H["Stylized after-tax terminal value"]
```

#### Worked numerical example

Illustrative assumptions, not historical results or an allocation recommendation:

| Input | Value |
|:--|--:|
| Underlying annual arithmetic mean | 12% |
| Underlying annual volatility | 25% |
| Bond annual log rate | 5% |
| Leveraged allocation | 50% |
| Leverage | 3× |
| Annual leveraged-fund cost | 0% |

Effective exposure is 150%. The base and selected portfolio log-growth approximations are

$$
g_X=0.12-0.5(0.25)^2=0.08875
$$

$$
g_P=0.5(0.05)+1.5(0.12)-0.5(1.5)^2(0.25)^2=0.1346875
$$

$$
w^*=\frac{3(0.12)-0.05}{9(0.25)^2}=55.11\%
$$

| Modeled strategy | Leveraged weight | Log growth | Pre-tax CAGR, $e^g-1$ |
|:--|--:|--:|--:|
| Base asset | — | 8.88% | 9.28% |
| 50/50 portfolio | 50.00% | 13.47% | 14.42% |
| Model optimum | 55.11% | 13.54% | 14.50% |

The example demonstrates the calculation and sensitivity to assumptions; changing the mean, volatility or costs can reverse the comparison.

#### Simplified tax model

The app simulates constant annual modeled return $q=e^g-1$, realizing a fraction $f$ of positive annual profits. With tax rate $\tau$, value $V$ and cost basis $B$:

$$
P=Vq,\qquad A=f\max(P,0),\qquad T=\tau A
$$

$$
V_{\text{new}}=V+P-T,\qquad B_{\text{new}}=B+A-T
$$

At the end of the horizon it deducts tax on remaining positive unrealized gains, then annualizes net terminal wealth. The base asset uses zero interim realization; portfolio alternatives use the selected realization fraction.

Using the preceding hypothetical parameters, $1 million initial capital, 20 years, 25% tax and 20% positive annual-profit realization for the portfolio:

| Modeled strategy | After-tax CAGR | After-tax terminal capital |
|:--|--:|--:|
| Base asset | 8.02% | $4,675,211 |
| 50/50 portfolio | 12.47% | $10,498,253 |
| Model optimum | 12.55% | $10,643,799 |

This is an illustrative model output, not a historical backtest. The realization rule is not a tax-lot simulation of actual rebalancing trades, and the optimal weight is calculated analytically from the pre-tax objective.

---

## 2. Options Calculator

**[Launch standalone manual app](https://option-calculator-kd4ralofl3g2kweswztled.streamlit.app/)**

| Implementation | Features | Data |
|:--|:--|:--|
| [option-calculator.py](option-calculator.py) | Options-chain table, Black–Scholes delta, manual CAGR, put ladder | Yahoo Finance + manual inputs |
| [option-calculator2.py](option-calculator2.py) | Standalone manual CAGR and put ladder | Manual inputs only; no external market data |

The hosted link displays the standalone manual version. The original option-chain version can be run locally.

### 2.1 Option-chain analytics

Select ticker, expiration, risk-free rate and strike range. The application obtains the underlying price from Yahoo Finance fast information (with a historical-close fallback), loads the calls and puts for the chosen expiration, and merges the two tables on strike.

The output includes last trade price, bid, ask, volume, open interest, implied volatility, delta, moneyness, period premium return and annualized premium yield. ITM contracts are highlighted; the table and raw option data can be inspected, with a CSV download for the merged table.

For time to expiry $T=\mathrm{DTE}/365$, spot $S$, strike $K$, risk-free rate $r$ and implied volatility $\sigma_{IV}$:

$$
d_1=\frac{\ln(S/K)+(r+\sigma_{IV}^2/2)T}{\sigma_{IV}\sqrt T}
$$

$$
\Delta_{\mathrm{call}}=\Phi(d_1),\qquad
\Delta_{\mathrm{put}}=\Phi(d_1)-1
$$

The implemented Black–Scholes delta does not include a dividend-yield term. DTE is calendar days (minimum one in the chain calculation). Delta is a sensitivity, not the empirical probability of touching the strike or a guaranteed assignment probability.

### 2.2 Manual CAGR calculator

<p align="center">
  <img src="assets/options-manual-cagr.webp" alt="Manual CAGR calculator interface and annualized premium yield metrics" width="100%">
</p>

*Actual application screenshot: manual inputs and output metrics. The visible premium field is 0.00 but the displayed output is from a previous calculation (1.50% period yield, consistent with a premium of 0.30 on a capital base of 20.00). The visible inputs and results should not be interpreted as one synchronized calculation.*


Let $p$ be premium per share and $C$ the capital base per share. For a cash-secured put $C=K$; for the call-chain metric $C=S$.

$$
R_{\mathrm{premium}}=\frac{p}{C}
$$

$$
R_{\mathrm{simple,annual}}=R_{\mathrm{premium}}\frac{365}{\mathrm{DTE}}
$$

$$
\boxed{R_{\mathrm{annualized}}=(1+R_{\mathrm{premium}})^{365/\mathrm{DTE}}-1}
$$

#### Example: strike $50, premium $2, DTE 84

| Metric | Value |
|:--|--:|
| Gross collateral for one standard contract | $5,000 |
| Premium collected | $200 |
| Period premium yield | 4.00% |
| Simple annualized premium yield | 17.38% |
| Compounded annualized premium yield (app's CAGR) | 18.58% |
| Net assignment cost per share, before fees | $48 |

The compounded annualized yield assumes hypothetical repetition of the same premium return; it is **not** the realized return of an option-selling strategy. Premiums, assignment outcomes, commissions, collateral interest and changes in the underlying affect actual results.

For a short put held to expiration, the payoff per share including premium is

$$
\Pi=p-\max(K-S_T,0)
$$

For the example, if the underlying expires at $40, the illustrative loss is $8/share ($800 for a standard contract), despite the initial $200 premium. This payoff illustration explains the risk; it is not a separate payoff-chart feature in the current code.

### 2.3 Manual Put Ladder Calculator

The ladder distributes a specified cash-collateral budget across three or four strikes. Allocation templates are **10/20/30/40** and **15/30/55**; the user can edit the weights (which must sum to 100%), strikes, premiums and DTE. In version 1, defaults can use the loaded option-chain underlying and expiration; version 2 uses fully manual inputs and fixed initial example values.

A standard contract is assumed to represent 100 shares. For capital budget $C$, target weight $a_i$, strike $K_i$, premium $p_i$:

$$
C_i^\mathrm{target}=Ca_i,\qquad
n_i=\left\lfloor\frac{Ca_i}{100K_i}\right\rfloor
$$

$$
C_i^\mathrm{used}=100n_iK_i,\qquad P_i=100n_ip_i
$$

$$
R_\mathrm{basket}=\frac{\sum_i P_i}{\sum_i C_i^\mathrm{used}}
$$

Unused capital equals budget minus used collateral. Users can add integer extra contracts, after which the app recalculates the basket and flags any total collateral excess.

```mermaid
flowchart TD
    A["Total collateral + DTE"] --> B["Select 3 or 4 legs"]
    B --> C["Enter allocation, strike, premium"]
    C --> D["Validate allocation = 100%"]
    D --> E["Floor target capital / contract collateral"]
    E --> F["Base ladder: contracts, premium, used funds"]
    F --> G["Optional extra contracts"]
    G --> H{"Collateral within budget?"}
    H -->|Yes| I["Final ladder + CSV"]
    H -->|No| J["Show collateral error"]
```

#### Worked example — verified in the live manual app

Default four-leg inputs: $100,000 capital and 365 calendar days.

| Leg | Weight | Strike | Premium/share | Contracts | Collateral | Premium cash | Net assignment/share |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 1 | 10% | $50 | $1.50 | 2 | $10,000 | $300 | $48.50 |
| 2 | 20% | $40 | $0.90 | 5 | $20,000 | $450 | $39.10 |
| 3 | 30% | $30 | $0.50 | 10 | $30,000 | $500 | $29.50 |
| 4 | 40% | $20 | $0.30 | 20 | $40,000 | $600 | $19.70 |
| **Total** | **100%** | — | — | **37** | **$100,000** | **$1,850** | — |

**Live app summary:** 37 contracts, $100,000 used collateral, $0 unused capital, 1.85% period yield and 1.85% annualized yield. Full assignment would represent 3,700 shares. These are calculator inputs, not market quotes or a recommendation.

<p align="center">
  <img src="assets/options-base-ladder.webp" alt="Base ladder summary and four-leg contract allocation with collateral and premium" width="100%">
</p>

*Actual application screenshot: the verified four-leg ladder, including 37 contracts, $1,850 in premium and $100,000 of used collateral.*


The app reports an **average assignment price** weighted by actual collateral:

$$
\bar K_{\mathrm{collateral}}=\frac{\sum_i K_i C_i^\mathrm{used}}{\sum_i C_i^\mathrm{used}}
$$

For this example the displayed value is $30.00. This is different from the actual average purchase price per share if all legs were assigned: $100,000 / 3,700 = $27.03 gross, or $98,150 / 3,700 = $26.53 net of premiums. The distinction matters when interpreting the displayed metric.

#### Example of leftover cash and extra contracts

For the manual app's three-leg defaults (15/30/55, strikes 50/35/20, premiums 1.50/0.70/0.30), $100,000 capital produces 3, 8 and 27 contracts. Used collateral is $97,000, premium cash is $1,820 and $3,000 remains unused. Adding one contract at strike $20 consumes an additional $2,000 and adds $30 premium, leaving $1,000 unused. This demonstrates the recalculation mechanically, not a suggested trade.

<p align="center">
  <img src="assets/options-extra-contracts.webp" alt="Editable extra-contract allocation and final ladder summary" width="100%">
</p>

*Actual application screenshot of the editable extra-contracts workflow, using the separate four-leg example. No extra contracts are added because the base ladder already uses all available capital; the final summary is unchanged.*


---

## 3. Drawdown Hit Probability

**[Python implementation](Drawdown%20Hit%20Probability2.py)**

The app contains two related, but distinct, historical estimators:

1. **Drawdown Probability Table** — a matrix of downside-hit frequencies for many horizons and thresholds.
2. **Put ITM Probability Calculator** — computes the probability of entering ITM at least once, expiring ITM, and recovering before expiration.

The application uses Yahoo Finance adjusted daily OHLC data, cached for one hour. It handles standard and MultiIndex columns, removes invalid or missing observations and duplicate dates, then sorts chronologically. The default ticker is SPY and start date is 2008-01-01. The selectable horizons range from 1 to 1,500 trading observations; the drawdown table includes predefined thresholds from 1% to 90%, and the independent put calculator accepts 0.1% to 99%.

### 3.1 Define the starting price

The user can choose one of three definitions of historical baseline $B_t$:

$$
B_t=\frac{H_t+L_t}{2},\quad B_t=C_t,\quad
\text{or}\quad B_t=L_t+\alpha(H_t-L_t)
$$

Here $H_t$, $L_t$ and $C_t$ are the starting day's high, low and close, and $\alpha\in[0,1]$.

For fractional threshold $x$ and horizon $h$ trading observations, the hypothetical strike is

$$
K_t=B_t(1-x)
$$

### 3.2 Forward minimum and drawdown-hit event

For each valid start day, exclude day $t$ and consider only the next $h$ observations:

$$
M_{t,h}=\min(L_{t+1},\ldots,L_{t+h})
$$

$$
D_{t,h}=\frac{M_{t,h}}{B_t}-1
$$

The drawdown table checks whether $D_{t,h}\leq-x$.

$$
\boxed{\widehat P_{\mathrm{hit}}(h,x)=
\frac{1}{N_h}\sum_{t\in\mathcal T_h}\mathbf 1\{M_{t,h}\leq K_t\}}
$$

The vectorized pandas implementation uses a rolling minimum shifted backwards by the horizon:

```python
min_future_low = low.rolling(window=h, min_periods=h).min().shift(-h)
```

This aligns the entire forward window with its starting day. Incomplete future windows are excluded, rather than being counted as non-hits. The app displays valid-window counts for every horizon and exports the probability matrix as CSV.



<p align="center">
  <img src="assets/drawdown-probability-matrix.webp" alt="SOXL historical drawdown-hit probability matrix across downside thresholds and trading-day horizons" width="100%">
</p>

*Actual application screenshot: SOXL historical downside-hit matrix, using adjusted close as the baseline and available data from March 11, 2010 through December 28, 2026. For example, the 60-trading-day, 20% downside threshold has an observed hit frequency of 49.33%.*

### 3.3 Put ITM: touch versus expiration

For the separate put calculator, touching the strike exactly is ATM, so the ITM tests are **strict inequalities**, unlike the drawdown table's inclusive threshold.

$$
A_t=\{M_{t,h}<K_t\},\qquad E_t=\{C_{t+h}<K_t\}
$$

| Output | Definition |
|:--|:--|
| Probability of touching ITM | $\widehat P(A)$ |
| Probability of expiring ITM | $\widehat P(E)$ |
| Never entered ITM | $1-\widehat P(A)$ |
| Touched ITM and recovered | $\widehat P(A\cap E^c)$ |
| Expired ATM or OTM | $1-\widehat P(E)$ |
| Conditional expiration probability | $\widehat P(E\mid A)$, undefined when no touch occurs |

The final close is obtained using `close.shift(-h)`. The app reports counts, probabilities, latest adjusted close, illustrative strike based on that latest close, and a bar-chart distribution of mutually exclusive outcomes. Historical strikes use the selected baseline; the displayed current illustrative strike always uses the latest close.

#### Actual application example — SOXL, 60 trading days and 20% threshold


<p align="center">
  <img src="assets/put-itm-inputs-results.webp" alt="SOXL put ITM calculator with 60 trading days, 20 percent threshold, and 4166 valid historical windows" width="100%">
</p>

*Inputs and sample information recorded in the screenshot: 60 trading observations, 20% below the baseline, latest adjusted close 39.64, illustrative strike 31.71, and 4,166 complete historical windows.*

The following frequencies are reproduced from the supplied application screenshots; they describe this particular historical sample, not future outcomes.

| Event | Occurrences | Historical frequency |
|:--|--:|--:|
| Entered ITM at least once | 2,055 | 49.33% |
| Expired ITM | 884 | 21.22% |
| Never entered ITM | 2,111 | 50.67% |
| Entered ITM and recovered | 1,171 | 28.11% |
| Expired ATM or OTM | 3,282 | 78.78% |
| Expired ITM given entered ITM | 884 / 2,055 | 43.02% |


<p align="center">
  <img src="assets/put-itm-historical-statistics.webp" alt="SOXL main and additional ITM frequencies and observed event counts" width="100%">
</p>

*Main and additional probabilities, including observed counts and conditional expiration frequency.*


<p align="center">
  <img src="assets/put-itm-distribution.webp" alt="Bar chart of mutually exclusive put ITM outcomes" width="100%">
</p>

*Distribution of the three mutually exclusive outcomes: expired ITM (21.22%), never entered ITM (50.67%), and entered ITM then recovered (28.11%). These account for all 4,166 windows.*


### 3.4 Worked path example

Assume the historical starting price is $100, the threshold is 20%, and the horizon is three trading observations. The hypothetical strike is $80.

| Example | Future daily LOWs | Expiration close | Inclusive drawdown hit | Entered ITM | Expired ITM |
|:--|:--|--:|:--:|:--:|:--:|
| A | 95, 78, 85 | 90 | Yes | Yes | No |
| B | 93, 82, 76 | 78 | Yes | Yes | Yes |
| C | 98, 91, 85 | 88 | No | No | No |
| D | 90, 80, 87 | 92 | Yes | No | No |
| E | 96, 88, 83 | 86 | No | No | No |

These five synthetic windows give:

| Statistic | Example calculation | Frequency |
|:--|:--|--:|
| Drawdown hit (inclusive) | 3/5 | 60% |
| Touched ITM (strict) | 2/5 | 40% |
| Expired ITM | 1/5 | 20% |
| Never entered ITM | 3/5 | 60% |
| Touched ITM and recovered | 1/5 | 20% |
| Expired ATM or OTM | 4/5 | 80% |
| Expired ITM given touched ITM | 1/2 | 50% |

```mermaid
flowchart TD
    START["Valid forward windows: 5"] -->|3 of 5| N["Never entered ITM: 60%"]
    START -->|2 of 5| T["Entered ITM: 40%"]
    T -->|1 of 5| R["Recovered by expiry: 20%"]
    T -->|1 of 5| E["Expired ITM: 20%"]
```

The real app processes historical data rather than these illustrative paths. Expiring ITM is not necessarily a net loss after the premium, and merely entering ITM does not automatically result in early assignment.

### 3.5 Practical interpretation of the probability matrix

Rows correspond to horizons and columns to downside thresholds. Each cell is the percentage of valid historical starting windows that hit the specified level within the horizon, using intraday LOWs.

For a fixed horizon, hits cannot become more frequent as the threshold grows. Across horizons, the sample of valid start dates changes, so comparisons can also reflect the different denominators. Overlapping windows are statistically dependent; the displayed frequency is not an independent binomial experiment or a forecast.

---

## 4. How the modules complement each other

These tools address different aspects of the same research problem; they do not share capital or run a combined backtest.

```mermaid
flowchart LR
    A["Portfolio research<br/>Mean, volatility, leverage, costs"] --> B["Volatility Harvesting<br/>Modeled portfolio growth"]
    C["Options research<br/>Strike, premium, DTE"] --> D["Option Calculator<br/>Premium and collateral"]
    E["Historical risk research<br/>OHLC, threshold, horizon"] --> F["Drawdown Calculator<br/>Touch and expiration frequencies"]
    B --> G["Compare assumptions and risk"]
    D --> G
    F --> G
```

For instance, a researcher can examine a hypothetical leveraged portfolio, calculate the collateral required for a proposed put ladder separately, and study empirical downside frequencies at corresponding relative thresholds. A common reference price and appropriate date conversion are needed: the option calculators use **calendar-day DTE**, while historical drawdown horizons count **trading observations**. The tools do not account for joint portfolio-and-option losses, margin calls or correlations between assigned positions.

## Repository structure

```text
Option-calculator/
├── .devcontainer/
├── assets/                  # Actual application screenshots
├── README.md
├── Vol_Havresting.py
├── volatility_harvesting_proof.md
├── option-calculator.py
├── option-calculator2.py
├── Drawdown Hit Probability2.py
└── requirements.txt
```

| File | Purpose |
|:--|:--|
| `Vol_Havresting.py` | Streamlit volatility-harvesting research lab |
| `volatility_harvesting_proof.md` | Mathematical derivation, including the general uncorrelated-assets case |
| `option-calculator.py` | Market-data option chain and manual calculators |
| `option-calculator2.py` | Standalone manual options calculators |
| `Drawdown Hit Probability2.py` | Historical drawdown matrix and put ITM probabilities |
| `requirements.txt` | Python package manifest |
| `.devcontainer/` | Development environment configuration directory |

## Installation and usage

Clone the repository and create an isolated Python environment:

```bash
git clone https://github.com/Amityaron/Option-calculator.git
cd Option-calculator
python -m venv .venv
```

Activate:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the repository's dependencies:

```bash
python -m pip install -r requirements.txt
```

The manifest lists Streamlit, matplotlib, yfinance, pandas_datareader, pandas, seaborn, SciPy, bayesian-optimization, Plotly and LooseVersion. NumPy is also directly imported by the applications, so it is useful to install or declare it explicitly. The manifest is unpinned; if unnecessary packages cause installation issues, the reviewed application scripts use the following core packages:

```bash
python -m pip install streamlit pandas numpy yfinance scipy plotly
```

Run any app independently:

```bash
# Volatility Harvesting
streamlit run Vol_Havresting.py

# Yahoo Finance option chain + manual calculators
streamlit run option-calculator.py

# Standalone manual options calculators
streamlit run option-calculator2.py

# Drawdown and put ITM probability
streamlit run "Drawdown Hit Probability2.py"
```

### Live deployments

| Application | URL |
|:--|:--|
| Volatility Harvesting Research Lab | [Open Streamlit app](https://jk9o3yuvzxwsdsujs3ukly.streamlit.app/) |
| Standalone Manual Options Calculators | [Open Streamlit app](https://option-calculator-kd4ralofl3g2kweswztled.streamlit.app/) |
| Market-data Option Chain | Run locally using the first option script |
| Drawdown & Put ITM Probability | Run locally using the drawdown script |

Both supplied unique live URLs were confirmed to display the corresponding applications, and the default manual four-leg ladder was tested successfully. Separate live URLs for the market-data option chain and drawdown app were not supplied.

## Model limitations

- **Volatility Harvesting:** a second-order log-growth model, not a realized historical strategy backtest. Real leveraged funds have daily reset, path dependence, financing costs, expenses and tracking differences. Actual bond returns may be volatile or correlated with stocks.
- **Tax:** the optional realization model is stylized and does not represent actual lot-level taxes, transaction-specific rules, loss offsets or a jurisdiction-specific tax calculation.
- **Options:** Yahoo last trade prices may be stale; ITM premiums include intrinsic value. The app's annualized premium yield is not expected strategy return. No bid/ask execution costs, exercise behavior, collateral interest or complete payoff simulations are included.
- **Put ladder:** gross cash-secured collateral is modeled assuming 100 shares per contract. The displayed collateral-weighted average assignment strike is not the share-weighted cost basis. The original market-data version permits zero strike input, which should be avoided because it is invalid for contract sizing; the standalone version enforces a positive minimum.
- **Drawdown probabilities:** historical OHLC data provide daily-range observations, not full intraday paths. Adjacent windows overlap, and regime changes, data gaps and selection bias limit inference. Do not interpret historical frequencies as risk-neutral option probabilities, assured assignment probabilities or forecasts.
- **Project scope:** no automated execution, risk-adjusted trading backtest, broker margin model or combined strategy simulation is implemented.

## Author

**Amit Yaron** — Data Scientist | Quantitative Researcher

[GitHub profile](https://github.com/Amityaron) · [Project repository](https://github.com/Amityaron/Option-calculator)

---

<div align="center">

Built with Python, mathematical finance, statistical analysis and Streamlit.

</div>
