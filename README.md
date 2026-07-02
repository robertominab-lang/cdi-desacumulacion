# CDI + Endowment Architecture — Decumulation Model

A reproducible Monte Carlo engine for long-horizon wealth planning based on the
**Cashflow-Driven Investment (CDI) + Endowment** architecture. The model
structurally separates wealth into a fixed-income *CDI sleeve*, whose maturity
proceeds are matched to a schedule of committed distributions, and an
*endowment sleeve* oriented toward the real preservation and growth of capital.
It then evaluates, through a large-scale vectorized simulation, whether this
architecture stochastically dominates a same-risk Markowitz allocation across
the relevant parameter space.

This repository accompanies the paper *A Cashflow-Driven Investment and
Endowment Architecture: Stochastic Dominance over Markowitz in Long-Horizon
Wealth Planning* and is provided so that reviewers and researchers can inspect,
run, and reproduce the results reported there.

---

## What the model does

Given an initial wealth `V₀`, a distribution rate, a planning horizon, and a set
of fixed-income and equity subfunds, the engine:

1. Splits wealth into a **CDI block** (term and floating subfunds), an
   **equity / risk-asset block**, and a **collection fund** buffer.
2. Simulates `N = 100,000` wealth paths over `T` annual periods using
   heavy-tailed Student-*t* equity innovations, an Ornstein–Uhlenbeck (Vasicek)
   short-rate process, and dynamic mark-to-market volatility for term
   instruments.
3. Finances the committed inflation-linked distributions each period from CDI
   maturities, falling back to the collection fund and, only as a last resort,
   to equity sales.
4. Runs a **three-level hierarchical optimization** (global CDI/equity ratio →
   internal equity weights → internal CDI weights) that lexicographically
   prioritizes ruin avoidance, then the probability of attaining the
   terminal-wealth objective, then expected value.
5. Compares the optimized portfolio against the **Markowitz efficient frontier**
   under *identical* market shocks (a controlled experiment), reporting
   objective probability, ruin probability, expected and percentile terminal
   wealth, and downside-risk metrics.

---

## Repository structure

| File | Role |
|------|------|
| `app.py` | Streamlit user interface: inputs, scenario configuration, and results dashboard |
| `modelo.py` | Core simulation engine — wealth decomposition, stochastic asset dynamics, multi-period Monte Carlo |
| `optimizacion.py` | Three-level hierarchical optimization (SLSQP) and Markowitz efficient frontier |
| `lseg_data.py` | Market-data integration layer (LSEG Workspace) |
| `exportar.py` | Report and chart export |
| `persistencia.py` | Local persistence of client / scenario configurations |
| `config.py` | Global parameters and default calibrations |
| `logging_config.py` | Centralized logging configuration |
| `run.py` | Application entry point |
| `test_*.py` | Test suite covering the model, optimization, export, and runner modules |
| `requirements.txt` | Exact dependency versions |

---

## Installation

Requires Python 3.11+ (developed on 3.12).

```bash
# 1. Clone the repository
git clone https://github.com/robertominab-lang/cdi-desacumulacion.git
cd cdi-desacumulacion

# 2. (Recommended) create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

## Running the application

```bash
streamlit run app.py
```

The application opens in your browser. Configure the initial wealth, distribution
rate, horizon, and the CDI and equity subfunds, then run the simulation to obtain
the optimized allocation and the Markowitz comparison.

## Running the tests

```bash
pytest
```

---

## Methodology

The full mathematical specification — wealth decomposition, stochastic asset
models, the multi-period simulation mechanics, the risk and return metrics, the
three-level optimization, and the construction of the Markowitz frontier — is
documented in Section 3 of the accompanying paper. Key modeling choices include:

- **Term subfunds** converge exactly to their contractual value at maturity
  (pull-to-par), so committed flows are funded with near-certainty irrespective
  of the interim market path.
- **Equity returns** follow a scaled multivariate Student-*t* distribution
  (`ν = 6`) generated via Cholesky decomposition, capturing excess kurtosis.
- **Floating subfunds** optionally follow a discretized Vasicek short-rate
  process with a bias-free exact discretization.
- **All portfolios compared** (Base, Optimal, Markowitz) operate on the same
  drawn shocks, isolating the effect of architecture from Monte Carlo variance.

---

## Citation

If you use this model, please cite:

> Mina, R., & [Co-author]. (2026). *A Cashflow-Driven Investment and Endowment
> Architecture: Stochastic Dominance over Markowitz in Long-Horizon Wealth
> Planning.* Working paper. Code available at
> https://github.com/robertominab-lang/cdi-desacumulacion

*(Update with the final journal reference once published.)*

---

## License

Released under the terms in [`LICENSE`](LICENSE).

## Contact

Roberto Miñá — roberto.minab@gmail.com
