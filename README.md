# Metropol Analytics Dashboard — Full Portfolio Prototype

A single, working Streamlit app covering **all six concepts**, structured
as modules inside Metropol's existing Analytics Dashboard — extending
modules that already exist (Portfolio Monitoring, Risk Exposure, Collection
Prioritization, Mobile Facilities) rather than pitching six separate tools.

This is the culmination of the concept portfolio: instead of six static
documents, one live app you can click through in the room.

## Important: what's real vs. illustrative here

No real Metropol data is used anywhere in this app — Metropol's bureau data
is private and wasn't available for this prototype. Beyond that, honesty
varies by module:

| Module | What's real | What's simplified |
|---|---|---|
| 1. Stress Test | **Real GARCH(1,1) fitting, real EVT tail modeling (Peaks-Over-Threshold / Generalized Pareto), real Monte Carlo simulation, real illustrative Kupiec backtest** — all running live | The historical FX series is synthetic, calibrated to a plausible KES/USD volatility regime (~7% annualized), since real CBK/market time series data wasn't available |
| 2. ML Score Layer | Real trained XGBoost + Logistic Regression, real SHAP | Data is synthetic (calibrated to CBK statistics) |
| 3. Data Validation | Real rule-based + Isolation Forest anomaly detection | CIP submission data is synthetic |
| 4. Crystobol Assistant | Real TF-IDF retrieval | No LLM call — retrieval only, not generation (see in-app note) |
| 5. Consumer Boost | — | Illustrative scoring rule, not a validated model |
| 6. Fraud & Identity | Real graph/network analysis (networkx) | Records are synthetic |

Every module states this in-app so it never overstates what's been built.

## The six modules

1. **Portfolio Monitoring — GARCH-EVT Stress Simulator** (Concept 1): fits a real GARCH(1,1) model and a real Extreme Value Theory tail distribution, runs a real Monte Carlo simulation, and shows a real illustrative Kupiec backtest — pick a confidence level (90/95/99%) and horizon, see the simulated FX depreciation distribution and resulting sector default-rate projections update live.
2. **Collection Prioritization — ML Score Layer** (Concept 2): live AUC comparison, browse flagged cases, see SHAP explanations for any flagged borrower.
3. **Validation & Processing — Data Quality** (Concept 3): 200 synthetic CIP submissions run through rule-based + statistical anomaly detection live.
4. **Crystobol Assistant — Explanation** (Concept 4): ask a question, see which internal document it retrieves and why.
5. **Mobile Facilities — Consumer Boost** (Concept 5): simulate a consumer linking mobile money/utility/rent history and see the score impact.
6. **Risk Exposure — Fraud & Identity** (Concept 6): a network graph of synthetic cross-lender records, with shared-identifier clusters highlighted.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Running it

```bash
streamlit run app.py
```

Opens automatically in your browser (usually `http://localhost:8501`).
First load takes a few seconds while Module 2's models train — everything
else is instant.

## Presenting this live

Use the sidebar to jump between modules as you walk through each concept
note. This is designed to be screen-shared directly in the meeting — every
module is interactive, not a static screenshot.

## Adapting each module for real Metropol data

- **Module 1**: replace the synthetic historical FX series with a real (downloaded) CBK/market time series of the same frequency — the GARCH-EVT-Monte Carlo-Kupiec pipeline itself needs no changes, since it's already real, just running on synthetic input.
- **Module 2**: swap `synthetic_kenya_credit_data.csv` for a real
  (anonymized) export with the same column structure.
- **Module 3**: point at real CIP submission logs instead of the generated
  sample.
- **Module 4**: replace the 5-document sample corpus with the full CRB
  regulation text and scoring documentation, and add an LLM call to
  generate the final plain-language answer from the retrieved passage.
- **Module 5**: replace the illustrative scoring rule with Metropol's
  actual Metro-Score weighting logic.
- **Module 6**: replace synthetic records with real (anonymized) cross-CIP
  identifiers.
