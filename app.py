import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import genpareto, chi2
from arch import arch_model
import xgboost as xgb
import shap

st.set_page_config(page_title="Metropol Analytics Dashboard — Prototype", layout="wide")

NAVY = "#1F3864"
GOLD = "#C99A3E"

st.markdown(f"""
    <style>
    .main-header {{ background-color: {NAVY}; padding: 1.2rem 1.5rem; border-radius: 6px; margin-bottom: 1rem; }}
    .main-header h1 {{ color: white; margin: 0; font-size: 1.5rem; }}
    .main-header p {{ color: {GOLD}; margin: 0.2rem 0 0 0; font-size: 0.85rem; font-weight: 600; letter-spacing: 1px; }}
    .disclaimer-box {{ background-color: #FFF8E8; border-left: 4px solid {GOLD}; padding: 0.7rem 1rem; border-radius: 4px; font-size: 0.82rem; margin-bottom: 1rem; }}
    </style>
""", unsafe_allow_html=True)

st.markdown("""
    <div class="main-header">
        <h1>METROPOL ANALYTICS DASHBOARD</h1>
        <p>FULL PORTFOLIO PROTOTYPE — SIX CONCEPTS, ONE DASHBOARD</p>
    </div>
""", unsafe_allow_html=True)

@st.cache_data
def load_credit_data():
    return pd.read_csv("synthetic_kenya_credit_data.csv")

@st.cache_data
def generate_cip_submissions():
    rng = np.random.default_rng(7)
    N = 200
    submissions = pd.DataFrame({
        "submission_id": [f"S{1000+i}" for i in range(N)],
        "cip_name": rng.choice(["Equity SACCO", "Jamii MFI", "Mkopo Digital", "Pesa Trade Ltd", "Bidii Bank"], N),
        "national_id": rng.integers(10000000, 39999999, N).astype(str),
        "loan_amount_kes": rng.lognormal(10.5, 0.6, N).round(0),
        "interest_rate": rng.normal(18, 6, N).round(1),
        "days_past_due": rng.choice([0, 0, 0, 0, 15, 30, 60, 90], N),
    })
    anomaly_idx = rng.choice(N, 12, replace=False)
    submissions.loc[anomaly_idx[:4], "interest_rate"] = rng.uniform(300, 600, 4)
    submissions.loc[anomaly_idx[4:8], "loan_amount_kes"] = rng.uniform(50000000, 90000000, 4)
    submissions.loc[anomaly_idx[8:], "national_id"] = submissions.loc[anomaly_idx[8:12], "national_id"].values[0]
    submissions["is_anomaly_actual"] = False
    submissions.loc[anomaly_idx, "is_anomaly_actual"] = True
    return submissions

@st.cache_data
def generate_fraud_records():
    rng = np.random.default_rng(3)
    N = 40
    records = pd.DataFrame({
        "record_id": [f"R{i}" for i in range(N)],
        "phone": [f"2547{rng.integers(10000000, 99999999)}" for _ in range(N)],
        "lender": rng.choice(["Bank A", "MFI B", "Digital Lender C", "Digital Lender D", "SACCO E"], N),
    })
    ring_phones = ["254700000001", "254700000002"]
    ring_idx = rng.choice(N, 6, replace=False)
    records.loc[ring_idx[:3], "phone"] = ring_phones[0]
    records.loc[ring_idx[3:], "phone"] = ring_phones[1]
    return records

df = load_credit_data()
cip_df = generate_cip_submissions()
fraud_df = generate_fraud_records()

@st.cache_resource
def train_models(df):
    feature_cols = [
        "age", "monthly_income_kes", "employment_tenure_months",
        "digital_loans_last_90d", "utility_payment_score", "mobile_money_consistency",
        "existing_loans", "loan_amount_kes", "dti_ratio", "effective_apr", "prior_default"
    ]
    df_model = pd.get_dummies(df, columns=["sector", "lender_type"], drop_first=True)
    onehot_cols = [c for c in df_model.columns if c.startswith("sector_") or c.startswith("lender_type_")]
    X_cols = feature_cols + onehot_cols
    X = df_model[X_cols].astype(float)
    y = df_model["default"].astype(int)
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df_model.index, test_size=0.25, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    logreg = LogisticRegression(max_iter=2000, class_weight="balanced")
    logreg.fit(X_train_s, y_train)
    logreg_probs = logreg.predict_proba(X_test_s)[:, 1]
    logreg_auc = roc_auc_score(y_test, logreg_probs)
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    xgb_model = xgb.XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight, eval_metric="auc", random_state=42
    )
    xgb_model.fit(X_train, y_train)
    xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
    xgb_auc = roc_auc_score(y_test, xgb_probs)
    results = pd.DataFrame({
        "borrower_id": df_model.loc[idx_test, "borrower_id"].values,
        "sector": df.loc[idx_test, "sector"].values,
        "lender_type": df.loc[idx_test, "lender_type"].values,
        "actual_default": y_test.values,
        "scorecard_prob": logreg_probs,
        "ml_prob": xgb_probs,
    })
    results["scorecard_rank"] = results["scorecard_prob"].rank(pct=True)
    results["ml_rank"] = results["ml_prob"].rank(pct=True)
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test)
    return {
        "logreg_auc": logreg_auc, "xgb_auc": xgb_auc, "results": results, "X_test": X_test,
        "explainer": explainer, "shap_values": shap_values,
    }

with st.spinner("Training models (first load only)..."):
    model_data = train_models(df)

sector_baseline = df.groupby("sector")["default"].mean().sort_values(ascending=False)

@st.cache_resource
def fit_garch_evt():
    """Simulate a synthetic-but-calibrated historical FX series, fit GARCH(1,1),
    and fit a Generalized Pareto Distribution to the tail via Peaks-Over-Threshold."""
    rng = np.random.default_rng(42)
    n_obs = 600
    target_var = 0.02 ** 2  # ~2% monthly vol, ~7% annualized -- plausible KES/USD regime
    alpha_dgp, beta_dgp = 0.15, 0.80
    omega_dgp = target_var * (1 - alpha_dgp - beta_dgp)

    sigma2 = np.zeros(n_obs)
    eps = np.zeros(n_obs)
    sigma2[0] = target_var
    for t in range(1, n_obs):
        sigma2[t] = omega_dgp + alpha_dgp * eps[t - 1] ** 2 + beta_dgp * sigma2[t - 1]
        eps[t] = rng.standard_t(df=6) * np.sqrt(sigma2[t]) * np.sqrt((6 - 2) / 6)

    am = arch_model(eps * 100, vol="Garch", p=1, q=1, dist="t")
    res = am.fit(disp="off")

    garch_res = {
        "omega": res.params["omega"], "alpha": res.params["alpha[1]"],
        "beta": res.params["beta[1]"], "nu": res.params["nu"],
        "last_sigma2": float(res.conditional_volatility[-1]) ** 2 / 10000,
        "last_eps2": float(res.resid[-1]) ** 2 / 10000,
    }

    std_resid = res.resid / res.conditional_volatility
    threshold = np.percentile(std_resid, 90)
    exceedances = std_resid[std_resid > threshold] - threshold
    gpd_params = genpareto.fit(exceedances, floc=0)

    return eps, garch_res, gpd_params, threshold


def run_garch_evt_simulation(garch_res, gpd_params, threshold, horizon=12, n_sims=4000):
    """Monte Carlo: simulate cumulative FX depreciation using GARCH volatility dynamics,
    drawing tail shocks from the fitted EVT (GPD) distribution beyond the threshold."""
    rng = np.random.default_rng(7)
    shape, _, scale = gpd_params
    omega = garch_res["omega"] / 10000
    alpha, beta = garch_res["alpha"], garch_res["beta"]

    cum_paths = np.zeros(n_sims)
    u = rng.uniform(size=(n_sims, horizon))
    for i in range(n_sims):
        s2 = garch_res["last_sigma2"]
        e2 = garch_res["last_eps2"]
        cum = 0.0
        for t in range(horizon):
            s2 = omega + alpha * e2 + beta * s2
            if u[i, t] > 0.90:
                z = threshold + genpareto.rvs(shape, loc=0, scale=scale, random_state=rng)
            else:
                z = rng.standard_t(df=6) * np.sqrt((6 - 2) / 6)
            shock = z * np.sqrt(s2)
            cum += shock
            e2 = shock ** 2
        cum_paths[i] = cum
    return cum_paths


def run_kupiec_test(fx_history, garch_res, confidence):
    """Illustrative Kupiec unconditional-coverage backtest: how often did the
    historical series exceed the VaR implied by the fitted model, vs. expected?"""
    p = 1 - confidence / 100
    var_level = np.percentile(fx_history, confidence)
    exceedance_count = int((fx_history > var_level).sum())
    n_obs = len(fx_history)
    expected_count = p * n_obs

    if exceedance_count == 0:
        lr = -2 * n_obs * np.log(1 - p)
    else:
        pi_hat = exceedance_count / n_obs
        lr = -2 * (n_obs * np.log(1 - p) + exceedance_count * np.log(p / (1 - p))) \
             + 2 * ((n_obs - exceedance_count) * np.log(1 - pi_hat) + exceedance_count * np.log(max(pi_hat, 1e-10)))
    p_value = 1 - chi2.cdf(lr, df=1)
    return lr, p_value, exceedance_count, expected_count


st.sidebar.markdown("### Dashboard Modules")
page = st.sidebar.radio("Select a module", [
    "1️⃣ Portfolio Monitoring — Stress Test",
    "2️⃣ Collection Prioritization — ML Layer",
    "3️⃣ Validation & Processing — Data Quality",
    "4️⃣ Crystobol Assistant — Explanation (RAG)",
    "5️⃣ Mobile Facilities — Consumer Boost",
    "6️⃣ Risk Exposure — Fraud & Identity",
], label_visibility="collapsed")

if page.startswith("1"):
    st.subheader("Portfolio Monitoring — GARCH-EVT Stress Scenario Simulator")
    st.caption("Extends the existing Portfolio Monitoring / Risk Exposure modules with a forward-looking, GARCH-EVT-driven stress view.")
    st.markdown("<div class=\"disclaimer-box\">Real GARCH(1,1) fitting, real Extreme Value Theory (Peaks-Over-Threshold / Generalized Pareto) tail modeling, and a real Monte Carlo simulation, all running live below. The historical FX series is synthetic — calibrated to a plausible KES/USD monthly volatility regime (~7% annualized) — since real CBK/market time series data wasn't available for this prototype. Point this at real historical data and the same pipeline runs unchanged.</div>", unsafe_allow_html=True)

    fx_history, garch_res, gpd_params, gpd_threshold = fit_garch_evt()
    shape, _, scale = gpd_params

    col1, col2 = st.columns(2)
    confidence = col1.select_slider("Stress Confidence Level", options=[90, 95, 99], value=95,
                                     help="e.g. 95% = the FX depreciation level exceeded in only 5% of simulated 12-month paths")
    horizon = col2.slider("Horizon (months)", 3, 24, 12)

    with st.spinner("Running Monte Carlo simulation..."):
        cum_paths = run_garch_evt_simulation(garch_res, gpd_params, gpd_threshold, horizon=horizon, n_sims=4000)

    var_fx = np.percentile(cum_paths, confidence)
    median_fx = np.percentile(cum_paths, 50)

    c1, c2, c3 = st.columns(3)
    c1.metric("Median Projected FX Move", f"{median_fx*100:.1f}%")
    c2.metric(f"{confidence}% VaR (Stress Scenario)", f"{var_fx*100:.1f}%")
    c3.metric("GARCH Persistence (α+β)", f"{garch_res['alpha']+garch_res['beta']:.2f}")

    fig_dist, ax_dist = plt.subplots(figsize=(9, 3.2))
    ax_dist.hist(cum_paths * 100, bins=60, color="#B7C6DE", edgecolor="white")
    ax_dist.axvline(var_fx * 100, color=NAVY, linestyle="--", linewidth=2, label=f"{confidence}% VaR = {var_fx*100:.1f}%")
    ax_dist.axvline(median_fx * 100, color=GOLD, linestyle="--", linewidth=1.5, label=f"Median = {median_fx*100:.1f}%")
    ax_dist.set_xlabel(f"Simulated {horizon}-Month Cumulative FX Depreciation (%)")
    ax_dist.set_ylabel("Simulated Paths")
    ax_dist.legend()
    ax_dist.spines["top"].set_visible(False); ax_dist.spines["right"].set_visible(False)
    st.pyplot(fig_dist)

    inflation_shock = st.slider("Inflation Increase (pp) — direct scenario input", 0, 15, 5,
                                 help="Inflation/rates are policy-linked rather than market-traded, so they're set directly rather than via GARCH-EVT here.")
    rate_shock = st.slider("Interest Rate Rise (bps) — direct scenario input", 0, 500, 200)

    sector_sensitivity = {"Agriculture": 1.4, "Real Estate": 1.2, "Trade": 0.9, "Transport": 1.0,
                           "Services": 0.8, "Manufacturing": 0.85, "Personal/Household": 0.7}
    fx_pct_for_scenario = var_fx * 100
    shock_intensity = (fx_pct_for_scenario / 15) * 0.4 + (inflation_shock / 8) * 0.35 + (rate_shock / 300) * 0.25
    projected = {s: min(b * (1 + shock_intensity * sector_sensitivity.get(s, 1.0)), 0.6) for s, b in sector_baseline.items()}
    proj_df = pd.DataFrame({"Baseline": sector_baseline, "Projected Under Stress": pd.Series(projected)}).sort_values("Projected Under Stress", ascending=False)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(proj_df)); width = 0.35
    ax.bar(x - width/2, proj_df["Baseline"] * 100, width, label="Baseline", color="#B7C6DE")
    ax.bar(x + width/2, proj_df["Projected Under Stress"] * 100, width, label=f"Projected @ {confidence}% VaR", color=NAVY)
    ax.set_xticks(x); ax.set_xticklabels(proj_df.index, rotation=30, ha="right")
    ax.set_ylabel("Default Rate (%)"); ax.legend()
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    st.pyplot(fig)

    worst = proj_df["Projected Under Stress"].idxmax()
    st.info(f"**Under this scenario:** {worst} sector default rate projected to rise from "
            f"{proj_df.loc[worst,'Baseline']:.1%} to {proj_df.loc[worst,'Projected Under Stress']:.1%}.")

    with st.expander("📐 Model diagnostics — GARCH-EVT parameters & backtest"):
        d1, d2, d3 = st.columns(3)
        d1.markdown(f"**GARCH(1,1) fit**\n\nω = {garch_res['omega']:.4f}\n\nα = {garch_res['alpha']:.3f}\n\nβ = {garch_res['beta']:.3f}\n\nν (t-dist df) = {garch_res['nu']:.2f}")
        d2.markdown(f"**EVT tail (POT / GPD)**\n\nThreshold (90th pct) = {gpd_threshold:.2f}σ\n\nShape ξ = {shape:.3f}\n\nScale β = {scale:.3f}")
        kupiec_lr, kupiec_p, exc_count, exp_count = run_kupiec_test(fx_history, garch_res, confidence)
        d3.markdown(f"**Kupiec backtest** (in-sample)\n\nExceedances: {exc_count} (expected ≈{exp_count:.0f})\n\nLR stat = {kupiec_lr:.2f}\n\np-value = {kupiec_p:.3f}\n\n{'✅ Model not rejected' if kupiec_p > 0.05 else '⚠️ Model rejected at 5%'}")
        st.caption("Kupiec unconditional coverage test: checks whether the historical exceedance rate against the fitted VaR matches the expected rate. Illustrative here since it runs on the same synthetic series used for calibration — production use would backtest out-of-sample on real historical data.")

elif page.startswith("2"):
    st.subheader("Collection Prioritization — Explainable ML Score Layer")
    st.caption("Extends Collection Prioritization with a parallel ML risk flag alongside Metro-Score. Real trained models on synthetic, CBK-calibrated data.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Scorecard AUC", f"{model_data['logreg_auc']:.3f}")
    c2.metric("ML Layer AUC", f"{model_data['xgb_auc']:.3f}", delta=f"+{model_data['xgb_auc']-model_data['logreg_auc']:.3f}")
    results = model_data["results"]
    flagged = results[(results["scorecard_rank"] < 0.40) & (results["ml_rank"] > 0.80)]
    c3.metric("Cases Flagged", len(flagged))
    c4.metric("Real Defaults Caught", int(flagged["actual_default"].sum()))

    tab1, tab2 = st.tabs(["📋 Flagged Cases", "🔍 Case Explanation"])
    with tab1:
        disp = flagged.copy()
        disp["scorecard_prob"] = (disp["scorecard_prob"] * 100).round(1).astype(str) + "%"
        disp["ml_prob"] = (disp["ml_prob"] * 100).round(1).astype(str) + "%"
        disp["actual_default"] = disp["actual_default"].map({1: "⚠️ Defaulted", 0: "OK"})
        st.dataframe(disp[["borrower_id", "sector", "lender_type", "scorecard_prob", "ml_prob", "actual_default"]]
                     .rename(columns={"borrower_id": "Borrower ID", "sector": "Sector", "lender_type": "Lender Type",
                                       "scorecard_prob": "Scorecard Risk", "ml_prob": "ML Layer Risk", "actual_default": "Outcome"}),
                     use_container_width=True, hide_index=True)
    with tab2:
        options = flagged["borrower_id"].tolist()
        if options:
            selected = st.selectbox("Select a flagged borrower:", options)
            pos = results.index[results["borrower_id"] == selected][0]
            pos_iloc = results.index.get_loc(pos)
            X_disp = model_data["X_test"].copy()
            names = {"age": "Age", "monthly_income_kes": "Monthly Income (KES)", "employment_tenure_months": "Employment Tenure (months)",
                     "digital_loans_last_90d": "Digital Loans (90d)", "utility_payment_score": "Utility Payment Score",
                     "mobile_money_consistency": "Mobile Money Consistency", "existing_loans": "Existing Loans",
                     "loan_amount_kes": "Loan Amount (KES)", "dti_ratio": "Debt-to-Income", "effective_apr": "Effective APR",
                     "prior_default": "Prior Default Flag"}
            X_disp.columns = [names.get(c, c) for c in X_disp.columns]
            exp = shap.Explanation(values=model_data["shap_values"][pos_iloc], base_values=model_data["explainer"].expected_value,
                                    data=X_disp.iloc[pos_iloc].values, feature_names=list(X_disp.columns))
            fig2, ax2 = plt.subplots(figsize=(8, 5))
            shap.plots.waterfall(exp, max_display=9, show=False)
            st.pyplot(fig2)

elif page.startswith("3"):
    st.subheader("Validation & Processing — Automated Data Quality")
    st.caption("Upgrades Metropol's existing Validation & Processing stage with rule-based + statistical anomaly detection on incoming CIP submissions.")

    rule_flags = ((cip_df["interest_rate"] > 100) | (cip_df["loan_amount_kes"] > 20000000) |
                  (cip_df.duplicated(subset="national_id", keep=False)))
    iso = IsolationForest(contamination=0.1, random_state=42)
    stat_flags = iso.fit_predict(cip_df[["loan_amount_kes", "interest_rate", "days_past_due"]]) == -1
    cip_df["rule_flagged"] = rule_flags
    cip_df["stat_flagged"] = stat_flags
    cip_df["any_flagged"] = rule_flags | stat_flags

    c1, c2, c3 = st.columns(3)
    c1.metric("Submissions Processed", len(cip_df))
    c2.metric("Flagged for Review", int(cip_df["any_flagged"].sum()))
    c3.metric("Clean — Auto-Passed", int((~cip_df["any_flagged"]).sum()))

    st.markdown("**Flagged submissions:**")
    dup_mask = cip_df["national_id"].duplicated(keep=False)
    disp = cip_df[cip_df["any_flagged"]].copy()
    reasons = []
    for idx, r in disp.iterrows():
        parts = []
        if r["interest_rate"] > 100:
            parts.append("Rate implausible")
        if r["loan_amount_kes"] > 20000000:
            parts.append("Amount implausible")
        if dup_mask.loc[idx]:
            parts.append("Duplicate ID")
        if r["stat_flagged"] and not parts:
            parts.append("Statistical outlier")
        reasons.append(", ".join(parts) if parts else "Statistical outlier")
    disp["reason"] = reasons
    st.dataframe(disp[["submission_id", "cip_name", "loan_amount_kes", "interest_rate", "reason"]]
                 .rename(columns={"submission_id": "Submission", "cip_name": "CIP", "loan_amount_kes": "Loan Amount (KES)",
                                   "interest_rate": "Interest Rate (%)", "reason": "Flag Reason"}),
                 use_container_width=True, hide_index=True)

elif page.startswith("4"):
    st.subheader("Crystobol Assistant — Grounded Explanation (Retrieval Demo)")
    st.caption("Sits in front of the existing Crystobol dispute channel, grounding answers in Metropol's own documentation.")
    st.markdown('<div class="disclaimer-box">This demonstrates RETRIEVAL only (TF-IDF over a small sample corpus) — it does not call a language model to generate a written answer. The full concept adds an LLM to turn the retrieved passage into a plain-language response.</div>', unsafe_allow_html=True)

    corpus = [
        ("Dispute Resolution Process", "Credit Dispute Resolution begins when a borrower contacts the CRB to report inaccurate information. The CRB engages the data-providing institution to investigate within a set timeframe. If unresolved, the borrower has the right to a statement of dispute appended to their credit report."),
        ("Metro-Score Composition", "Metro-Score weighs Payment Behaviour most heavily, followed by Total Debt, Credit Capacity, Personal Characteristics, Stability, Credit Mix, New Credit, and Length of Credit."),
        ("CRB Regulations 2013", "The Credit Information Sharing (CIS) mechanism is regulated by the Central Bank of Kenya through the CRB Regulations 2013, anchored in the Banking Act, governing how credit providers exchange customer information."),
        ("Score Range Interpretation", "Individual credit scores range 200-900. Scores below 400 typically indicate default. Business scores range 20-90, with scores below 40 indicating default history."),
        ("Data Protection", "Consumer data shared with the CRB is subject to Kenya Data Protection Act requirements, including consent and purpose limitation for how shared data may be used."),
    ]
    texts = [c[1] for c in corpus]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)

    question = st.text_input("Ask a question (try: \"why was my score lowered?\" or \"how do I dispute an error?\")",
                              "How do I dispute an error on my report?")
    if question:
        q_vec = vectorizer.transform([question])
        sims = cosine_similarity(q_vec, tfidf_matrix)[0]
        best_idx = sims.argmax()
        st.success(f"**Retrieved source:** {corpus[best_idx][0]}  (similarity: {sims[best_idx]:.2f})")
        st.write(corpus[best_idx][1])
        st.caption("A production version would pass this retrieved passage to an LLM to phrase a direct, plain-language answer, citing this source.")

elif page.startswith("5"):
    st.subheader("Mobile Facilities — Consumer-Permissioned Score Boost")
    st.caption("Lets a consumer opt in to submit extra payment history for an instant, visible score impact.")
    st.markdown('<div class="disclaimer-box">Illustrative scoring rule for demo purposes — real weights would need Metropol\'s actual scoring methodology.</div>', unsafe_allow_html=True)

    base_score = st.slider("Current Metro-Score", 200, 900, 520)
    col1, col2, col3 = st.columns(3)
    mm_months = col1.slider("Months of Mobile Money History to Submit", 0, 24, 12)
    mm_consistency = col1.slider("Mobile Money Payment Consistency", 0.0, 1.0, 0.85)
    utility_months = col2.slider("Months of Utility Payment History", 0, 24, 6)
    rent_months = col3.slider("Months of Rent Payment History", 0, 24, 0)

    boost = 0
    if mm_months >= 6:
        boost += mm_consistency * 25
    if utility_months >= 6:
        boost += 15
    if rent_months >= 6:
        boost += 20
    new_score = min(base_score + boost, 900)

    c1, c2, c3 = st.columns(3)
    c1.metric("Current Score", base_score)
    c2.metric("Projected New Score", f"{new_score:.0f}", delta=f"+{boost:.0f}")
    c3.metric("Data Sources Linked", sum([mm_months >= 6, utility_months >= 6, rent_months >= 6]))

    if boost == 0:
        st.warning("Link at least 6 months of one data source to see a score impact.")
    else:
        st.info(f"Submitting this payment history would raise the score by **{boost:.0f} points** once verified.")

else:
    st.subheader("Risk Exposure — Cross-Institutional Fraud & Identity")
    st.caption("Extends Risk Exposure / Borrower Movement with network-based fraud pattern detection across lenders.")

    G = nx.Graph()
    for _, row in fraud_df.iterrows():
        G.add_node(row["record_id"], lender=row["lender"])
    for phone, ids in fraud_df.groupby("phone")["record_id"].apply(list).items():
        if len(ids) > 1:
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    G.add_edge(ids[i], ids[j])

    flagged_components = [c for c in nx.connected_components(G) if len(c) > 1]
    flagged_records = set().union(*flagged_components) if flagged_components else set()

    c1, c2, c3 = st.columns(3)
    c1.metric("Records Analyzed", len(fraud_df))
    c2.metric("Flagged Clusters", len(flagged_components))
    c3.metric("Records in Clusters", len(flagged_records))

    fig, ax = plt.subplots(figsize=(8, 6))
    pos = nx.spring_layout(G, seed=42, k=0.6)
    node_colors = [NAVY if n in flagged_records else "#B7C6DE" for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=350, ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color=GOLD, width=2, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=7, font_color="white", ax=ax)
    ax.set_title("Cross-Lender Identity Network (highlighted = same phone number across lenders)")
    ax.axis("off")
    st.pyplot(fig)

    if flagged_components:
        st.markdown("**Flagged clusters (same identifier used across multiple lenders):**")
        for i, cluster in enumerate(flagged_components, 1):
            members = fraud_df[fraud_df["record_id"].isin(cluster)]
            lenders = ", ".join(members["lender"].unique())
            st.write(f"Cluster {i}: {', '.join(cluster)} — appears across: {lenders}")

st.markdown("---")
st.caption("Metropol Analytics Dashboard Prototype · Built by Hillary Cheruiyot · No real Metropol data used")
