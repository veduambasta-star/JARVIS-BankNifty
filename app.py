
import os
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# --------------------------------------------------
# JARVIS CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="JARVIS | Bank Nifty Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


import zipfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE_DIR, "banknifty_dashboard_data")

ZIP_PATH = os.path.join(BASE_DIR, "banknifty_dashboard_data.zip")

if not os.path.exists(DATA) and os.path.exists(ZIP_PATH):
    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(DATA)


# --------------------------------------------------
# IRON MAN INSPIRED DESIGN
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at top right,
    #18202c 0%, #090d14 45%, #05070b 100%);
    color: #f2f5f9;
}
section[data-testid="stSidebar"] {
    background: #101722;
    border-right: 1px solid #26384b;
}
h1, h2, h3 {
    color: #f3b544 !important;
}
p, label, span {
    color: #d8e1ed;
}
div[data-testid="stMetric"] {
    background: linear-gradient(135deg,#172332,#101722);
    border: 1px solid #34485e;
    padding: 16px;
    border-radius: 12px;
}
div[data-testid="stMetricValue"] {
    color: #00d9ff;
}
div.stButton > button {
    background: linear-gradient(90deg,#a91d2b,#e33b42);
    color: white;
    border: none;
    border-radius: 8px;
}
.jarvis-header {
    padding: 24px;
    border: 1px solid #34485e;
    border-radius: 16px;
    background: linear-gradient(120deg,#151e2a,#101722);
    margin-bottom: 22px;
}
.jarvis-sub {
    color: #00d9ff;
    letter-spacing: 3px;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# DATA LOADER
# --------------------------------------------------

@st.cache_data
def load_csv(filename):
    path = os.path.join(DATA, filename)
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()

prices = load_csv("adjusted_prices.csv")
returns = load_csv("common_returns.csv")
volatility = load_csv("rolling_volatility.csv")
correlation = load_csv("correlation_matrix.csv")
integrated = load_csv("integrated_forecast.csv")
alerts = load_csv("financial_alerts.csv")
lstm = load_csv("lstm_forecast.csv")
gru = load_csv("gru_forecast.csv")
price_comparison = load_csv("banknifty_price_comparison.csv")
var_metrics = load_csv("var_metrics.csv")
garch = load_csv("garch_forecast.csv")
forecast_comparison = load_csv("banknifty_forecast_comparison.csv")

# Convert date fields
for df in [prices, returns, volatility]:
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")


# --------------------------------------------------
# INTERPRETATION PANEL
# --------------------------------------------------
def show_interpretation(heading, explanation):
    st.markdown(
        f'''
        <div style='background:linear-gradient(120deg,#142333,#101722);
                    border-left:3px solid #00D9FF;border-radius:9px;
                    padding:13px 16px;margin:4px 0 18px 0;'>
            <div style='color:#00D9FF;font-size:12px;font-weight:700;
                        letter-spacing:1px;margin-bottom:6px;'>
                ◈ {heading}
            </div>
            <div style='color:#D8E1ED;font-size:13px;line-height:1.65;'>
                {explanation}
            </div>
        </div>
        ''' ,
        unsafe_allow_html=True
    )



def numeric_series(df, column):
    if df.empty or column not in df.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(df[column], errors="coerce").dropna()


def price_interpretation(df, column, label="selected instrument"):
    values = numeric_series(df, column)
    if len(values) < 2:
        return f"Not enough valid observations are available to interpret {label}."
    first, last = float(values.iloc[0]), float(values.iloc[-1])
    change = (last / first - 1) * 100 if first else 0.0
    high, low = float(values.max()), float(values.min())
    trend = "increased" if change > 0 else "decreased" if change < 0 else "remained broadly unchanged"
    return (f"For {label}, the displayed period begins at {first:,.2f} and ends at {last:,.2f}. "
            f"The net change is {change:+.2f}%, so the price {trend} over this selected period. "
            f"The highest displayed value is {high:,.2f} and the lowest is {low:,.2f}. "
            "The line shows historical movement, not a forecast; sharp rises or falls identify periods of larger price changes.")


def return_distribution_interpretation(df, column):
    values = numeric_series(df, column)
    if values.empty:
        return "There are no valid return observations for the selected instrument."
    mean, median, std = float(values.mean()), float(values.median()), float(values.std())
    positive, negative = int((values > 0).sum()), int((values < 0).sum())
    q05, q95 = [float(x) for x in values.quantile([.05, .95])]
    skew = float(values.skew()) if len(values) > 2 else 0.0
    return (f"The distribution contains {len(values):,} daily return observations for {column}. "
            f"The mean is {mean:.4f}% and the median is {median:.4f}%, with a standard deviation of {std:.4f}%. "
            f"There are {positive:,} positive days and {negative:,} negative days. "
            f"The central 90% range runs from {q05:.4f}% to {q95:.4f}%. "
            f"Skewness is {skew:.2f}; a non-zero value indicates asymmetry. Wider tails and extreme bars indicate larger daily movements.")


def correlation_interpretation(matrix, selected=None):
    if matrix.empty:
        return "Correlation values are not available."
    corr = matrix.apply(pd.to_numeric, errors="coerce")
    if selected and selected in corr.columns:
        vals = corr[selected].drop(labels=[selected], errors="ignore").dropna()
        if vals.empty:
            return f"No valid pairwise correlations are available for {selected}."
        strongest_pos = vals.idxmax()
        strongest_neg = vals.idxmin()
        return (f"For {selected}, the strongest positive relationship in the displayed matrix is with {strongest_pos} "
                f"({vals[strongest_pos]:.3f}); the weakest/most negative is with {strongest_neg} ({vals[strongest_neg]:.3f}). "
                "Values closer to +1 indicate stronger positive co-movement, values closer to -1 indicate movement in opposite directions, "
                "and values near 0 indicate weak linear association. Correlation does not establish causation.")
    upper = corr.where(~(pd.DataFrame([[False if i == j else j < i for j in range(len(corr.columns))]
                                      for i in range(len(corr.columns))], index=corr.index, columns=corr.columns)))
    pairs = upper.stack().dropna()
    if pairs.empty:
        return "The matrix does not contain enough valid pairwise values for interpretation."
    hi, lo = pairs.idxmax(), pairs.idxmin()
    return (f"The strongest positive pair is {hi[0]} and {hi[1]} ({pairs.max():.3f}); "
            f"the most negative pair is {lo[0]} and {lo[1]} ({pairs.min():.3f}). "
            "Positive values indicate co-movement, negative values indicate opposite movement, and values near zero indicate weak linear association. "
            "Correlation does not prove causation.")


def var_interpretation(df, ticker):
    if df.empty or not {"Model", "MAE", "RMSE"}.issubset(df.columns):
        return "VAR comparison metrics are not available in the expected format."
    d = df.copy()
    for c in ["MAE", "RMSE"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["MAE", "RMSE"])
    if d.empty:
        return "No valid VAR error metrics are available for this instrument."
    best_mae = d.loc[d["MAE"].idxmin()]
    best_rmse = d.loc[d["RMSE"].idxmin()]
    return (f"For {ticker}, {best_mae['Model']} has the lowest MAE ({best_mae['MAE']:.6f}), "
            f"while {best_rmse['Model']} has the lowest RMSE ({best_rmse['RMSE']:.6f}). "
            "Lower MAE means smaller average absolute errors; lower RMSE means smaller errors overall while penalising large misses more heavily. "
            "If the metrics favour different models, the preferred model depends on which error behaviour matters most.")


def volatility_interpretation(df):
    if df.empty or "GARCH_Volatility_%" not in df.columns:
        return "The integrated volatility forecast is unavailable."
    v = numeric_series(df, "GARCH_Volatility_%")
    if v.empty:
        return "No valid volatility forecasts are available."
    first, last = float(v.iloc[0]), float(v.iloc[-1])
    change = last - first
    trend = "rising" if change > 0 else "falling" if change < 0 else "stable"
    risk_counts = df["Risk_Category"].value_counts().to_dict() if "Risk_Category" in df.columns else {}
    risk_text = ", ".join(f"{k}: {v}" for k, v in risk_counts.items()) if risk_counts else "risk categories not supplied"
    return (f"The displayed annualised volatility forecast starts at {first:.2f}% and ends at {last:.2f}%, "
            f"showing a {trend} pattern over the forecast horizon (change: {change:+.2f} percentage points). "
            f"Risk-category distribution: {risk_text}. Higher volatility means wider expected return fluctuations, not necessarily a price decline. "
            "These are model-based risk estimates, not certainty about future market conditions.")


def price_comparison_interpretation(df):
    required = {"LSTM_Predicted_Price", "GRU_Predicted_Price"}
    if df.empty or not required.issubset(df.columns):
        return "The LSTM-versus-GRU predicted-price comparison is unavailable."
    a, b = numeric_series(df, "LSTM_Predicted_Price"), numeric_series(df, "GRU_Predicted_Price")
    n = min(len(a), len(b))
    if n == 0:
        return "No valid predicted prices are available for comparison."
    a, b = a.iloc[:n], b.iloc[:n]
    gap = (a - b).abs()
    return (f"Across {n} forecast day(s), the average absolute price gap between LSTM and GRU is {gap.mean():,.2f}; "
            f"the largest gap is {gap.max():,.2f}. On the final displayed day, LSTM estimates {a.iloc[-1]:,.2f} "
            f"and GRU estimates {b.iloc[-1]:,.2f}. A smaller gap indicates closer model estimates, while a larger gap indicates greater model disagreement. "
            "Agreement does not guarantee accuracy.")


def alerts_interpretation(df):
    if df.empty:
        return "No alert records match the current selection."
    total = len(df)
    direction_col = "Directional_Disagreement"
    disagreement = int(df[direction_col].fillna(False).astype(bool).sum()) if direction_col in df.columns else 0
    risk = df["Risk_Category"].value_counts().to_dict() if "Risk_Category" in df.columns else {}
    risk_text = ", ".join(f"{k}: {v}" for k, v in risk.items()) if risk else "risk categories unavailable"
    return (f"The current view contains {total} alert record(s), of which {disagreement} flag directional disagreement between LSTM and GRU. "
            f"Risk-category breakdown: {risk_text}. Disagreement means the models point in different return directions; it is a prompt to review uncertainty, "
            "not a buy/sell instruction.")


def performance_interpretation(df, model_label="model"):
    if df.empty:
        return f"No {model_label} performance results are available."
    cols = [c for c in ["MAE", "RMSE", "Directional_Accuracy"] if c in df.columns]
    if not cols:
        return f"The {model_label} results do not contain recognised performance metrics."
    parts = []
    for c in cols:
        vals = numeric_series(df, c)
        if not vals.empty:
            parts.append(f"{c.replace('_', ' ')} ranges from {vals.min():.6f} to {vals.max():.6f}")
    return (f"The displayed {model_label} results show " + "; ".join(parts) +
            ". For MAE and RMSE, lower values indicate smaller forecast errors; for directional accuracy, higher percentages indicate more correct direction calls. "
            "Compare models on the same test sample and scale.")

def forecast_table_interpretation(df):
    """Explain the values currently displayed in the integrated forecast table."""
    cols = ["Day", "LSTM_Return_%", "GRU_Return_%", "Average_Return_%"]
    if df.empty or not all(c in df.columns for c in cols):
        return "Interpretation unavailable: the forecast table does not contain all required columns."
    data = df[cols].copy()
    for c in cols[1:]:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    data = data.dropna(subset=cols[1:])
    if data.empty:
        return "Interpretation unavailable: there are no valid numeric forecast values."

    avg = data["Average_Return_%"]
    positive, negative, neutral = int((avg > 0).sum()), int((avg < 0).sum()), int((avg == 0).sum())
    mean_avg = float(avg.mean())
    mean_lstm = float(data["LSTM_Return_%"].mean())
    mean_gru = float(data["GRU_Return_%"].mean())
    opposite = (data["LSTM_Return_%"] * data["GRU_Return_%"] < 0)
    disagreement_count = int(opposite.sum())
    gaps = (data["LSTM_Return_%"] - data["GRU_Return_%"]).abs()
    max_idx = gaps.idxmax()
    max_gap, max_day = float(gaps.loc[max_idx]), str(data.loc[max_idx, "Day"])

    if mean_avg > 0:
        overall = f"The average combined forecast return is positive ({mean_avg:.4f}%), indicating a mildly upward model outlook across the displayed horizon."
    elif mean_avg < 0:
        overall = f"The average combined forecast return is negative ({mean_avg:.4f}%), indicating a mildly downward model outlook across the displayed horizon."
    else:
        overall = "The average combined forecast return is zero, indicating a neutral model outlook across the displayed horizon."

    distribution = f"The combined forecast is positive on {positive} day(s), negative on {negative} day(s)"
    if neutral:
        distribution += f", and zero on {neutral} day(s)"
    distribution += "."

    if disagreement_count:
        agreement = f"LSTM and GRU predict opposite directions on {disagreement_count} of {len(data)} day(s). Their largest gap is {max_gap:.4f} percentage points on {max_day}, signalling comparatively higher model uncertainty for that day."
    else:
        agreement = f"LSTM and GRU agree on the direction across all {len(data)} displayed day(s). Their largest numerical gap is {max_gap:.4f} percentage points on {max_day}."

    return (f"{overall} {distribution} The mean LSTM estimate is {mean_lstm:.4f}% and the mean GRU estimate is {mean_gru:.4f}%. "
            f"{agreement} These are model estimates, not guaranteed market returns or trading recommendations.")

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------


st.sidebar.markdown("## ⚡ J.A.R.V.I.S.")
st.sidebar.caption("BANK NIFTY INTELLIGENCE SYSTEM")

st.sidebar.divider()

with st.sidebar.expander("📘 PROJECT INFORMATION", expanded=True):

    st.markdown("""
    <div style="
        background: #172435;
        padding: 14px;
        border-radius: 10px;
        border-left: 3px solid #00D9FF;
    ">

    <p style="color:#00D9FF; font-size:12px; font-weight:bold;">
    PROJECT TITLE
    </p>

    <p style="font-size:13px; color:#FFFFFF; line-height:1.6;">
    Multivariate Time Series Forecasting of Bank Nifty and Its
    Constituents Using Statistical and Deep Learning Techniques
    </p>

    <hr style="border-color:#34485E;">

    <p style="color:#00D9FF; font-size:12px; font-weight:bold;">
    SUBMITTED BY
    </p>

    <p style="color:#FFFFFF; font-size:14px;">
    Vedansh Ambasta
    </p>

    <p style="color:#D8E1ED; font-size:12px;">
    Roll No: 240102069
    </p>

    <hr style="border-color:#34485E;">

    <p style="color:#00D9FF; font-size:12px; font-weight:bold;">
    SUBJECT
    </p>

    <p style="color:#FFFFFF; font-size:14px;">
    FTBA
    </p>

    <hr style="border-color:#34485E;">

    <p style="color:#00D9FF; font-size:12px; font-weight:bold;">
    SUBMITTED TO
    </p>

    <p style="color:#FFFFFF; font-size:14px;">
    Santosh Kumar Srivastava
    </p>

    </div>
    """, unsafe_allow_html=True)

st.sidebar.divider()


page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Command Centre",
        "Market Explorer",
        "Forecast Engine",
        "Volatility Scanner",
        "Model Comparison",
        "Actual vs Predicted",
        "Risk Analytics Centre",
        "Market Sentiment",
        "Market Stress Testing",
        "Python Analysis & Methodology",
        "Alert Centre"
    ]
)

st.sidebar.divider()
st.sidebar.caption("SYSTEM STATUS")
st.sidebar.success("DATASETS LOADED")
st.sidebar.info("Forecast Horizon: 5 Trading Days")
st.sidebar.caption("Models: VAR | GARCH | LSTM | GRU")

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="jarvis-header">
    <h1>⚡ J.A.R.V.I.S.</h1>
    <h3 style="color:#00d9ff !important;">
        BANK NIFTY INTELLIGENCE SYSTEM
    </h3>
    <p>Multivariate Forecasting | Deep Learning | Risk Analytics</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# COMMAND CENTRE
# --------------------------------------------------

if page == "Command Centre":

    st.subheader("◈ COMMAND CENTRE")
    st.caption("Your consolidated Bank Nifty market intelligence dashboard.")

    if not prices.empty:
        tickers = [c for c in prices.columns if c != "Date"]
        latest_date = prices["Date"].max()
        latest_price = prices.dropna(subset=["^NSEBANK"]).iloc[-1]["^NSEBANK"]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("BANK NIFTY", f"{latest_price:,.2f}")
        c2.metric("INSTRUMENTS", len(tickers))
        c3.metric("HISTORICAL OBSERVATIONS", f"{len(prices):,}")
        c4.metric("LATEST DATA DATE", latest_date.strftime("%d %b %Y"))
        show_interpretation(
            "MARKET SNAPSHOT — KEY FIGURES",
            f"The latest available Bank Nifty observation is dated {latest_date:%d %b %Y}, "
            f"with a displayed index level of {latest_price:,.2f}. "
            f"The price dataset currently contains {len(prices):,} date row(s) and {len(tickers)} instrument column(s). "
            "These figures describe the loaded historical dataset; they are not live exchange quotes."
        )

    st.divider()

    left, right = st.columns([1.7, 1])

    with left:
        st.markdown("### BANK NIFTY — Historical Price")

        if not prices.empty:
            start = prices["Date"].min().date()
            end = prices["Date"].max().date()

            date_range = st.date_input(
                "Select historical date range",
                value=(start, end),
                min_value=start,
                max_value=end
            )

            if isinstance(date_range, tuple) and len(date_range) == 2:
                filtered = prices[
                    (prices["Date"].dt.date >= date_range[0]) &
                    (prices["Date"].dt.date <= date_range[1])
                ]

                fig = px.line(
                    filtered,
                    x="Date",
                    y="^NSEBANK",
                    template="plotly_dark",
                    title="Bank Nifty Historical Price"
                )
                fig.update_traces(line_color="#00d9ff", line_width=2)
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    hovermode="x unified"
                )
                st.plotly_chart(fig, use_container_width=True)
                show_interpretation("HISTORICAL PRICE",
                    price_interpretation(filtered, "^NSEBANK", "Bank Nifty"))

    with right:
        st.markdown("### FIVE-DAY FORECAST")

        if not integrated.empty:
            st.dataframe(
                integrated[[
                    "Day", "LSTM_Return_%",
                    "GRU_Return_%", "Average_Return_%"
                ]].round(4),
                use_container_width=True,
                hide_index=True
            )

            avg_forecast = pd.to_numeric(integrated["Average_Return_%"], errors="coerce").dropna()
            avg_forecast_value = float(avg_forecast.mean()) if not avg_forecast.empty else float("nan")
            st.metric(
                "Average Forecast Return",
                f"{avg_forecast_value:.4f}%" if pd.notna(avg_forecast_value) else "N/A"
            )
            show_interpretation("AVERAGE FORECAST RETURN — METRIC",
                f"The displayed metric is the arithmetic mean of the Average_Return_% values across {len(avg_forecast)} forecast day(s): "
                f"{avg_forecast_value:.4f}%. A positive value indicates a positive average model estimate over this horizon; "
                "a negative value indicates a negative average estimate. It is not a guaranteed realised return.")
            show_interpretation(
                "WHAT THIS FIVE-DAY FORECAST MEANS",
                forecast_table_interpretation(integrated)
            )

    st.divider()

    st.markdown("### LIVE MODEL ALERTS")

    if not alerts.empty:
        st.dataframe(
            alerts[[
                "Day", "Forecast_Direction",
                "Risk_Category", "Final_Alert"
            ]],
            use_container_width=True,
            hide_index=True
        )
        show_interpretation("LIVE MODEL ALERTS", alerts_interpretation(alerts))

# --------------------------------------------------
# MARKET EXPLORER
# --------------------------------------------------

elif page == "Market Explorer":

    st.subheader("◈ MARKET EXPLORER")
    st.caption("Explore historical prices, returns and stock relationships.")

    if not prices.empty:
        tickers = [c for c in prices.columns if c != "Date"]

        selected = st.selectbox("Select Instrument", tickers)

        fig = px.line(
            prices,
            x="Date",
            y=selected,
            title=f"{selected} — Historical Adjusted Price",
            template="plotly_dark"
        )
        fig.update_traces(line_color="#00d9ff")
        st.plotly_chart(fig, use_container_width=True)
        show_interpretation("HISTORICAL ADJUSTED PRICE",
            price_interpretation(prices, selected, selected))

        if not returns.empty:
            st.markdown("### Daily Return Distribution")

            fig2 = px.histogram(
                returns,
                x=selected,
                nbins=60,
                title=f"{selected} — Daily Returns",
                template="plotly_dark"
            )
            st.plotly_chart(fig2, use_container_width=True)
            show_interpretation("DAILY RETURN DISTRIBUTION",
                return_distribution_interpretation(returns, selected))

    if not correlation.empty:
        st.markdown("### CORRELATION MATRIX")

        corr = correlation.set_index("Unnamed: 0")
        fig3 = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            template="plotly_dark"
        )
        st.plotly_chart(fig3, use_container_width=True)
        show_interpretation("CORRELATION MATRIX",
            correlation_interpretation(corr))

# --------------------------------------------------
# FORECAST ENGINE
# --------------------------------------------------

elif page == "Forecast Engine":

    st.subheader("◈ FIVE-DAY FORECAST ENGINE")

    model = st.selectbox(
        "Select Forecast Model",
        ["LSTM", "GRU"]
    )

    forecast_df = lstm if model == "LSTM" else gru

    if not forecast_df.empty:
        forecast_df = forecast_df.copy()
        forecast_df.rename(
            columns={"Unnamed: 0": "Forecast Day"},
            inplace=True
        )

        tickers = [c for c in forecast_df.columns if c != "Forecast Day"]
        selected = st.selectbox(
            "Select Instrument",
            tickers,
            key="forecast_ticker"
        )

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=forecast_df["Forecast Day"],
            y=forecast_df[selected],
            marker_color="#00d9ff",
            name=model
        ))

        fig.update_layout(
            title=f"{selected} — {model} Forecasted Returns",
            template="plotly_dark",
            yaxis_title="Forecast Return (%)"
        )

        st.plotly_chart(fig, use_container_width=True)
        selected_values = pd.to_numeric(forecast_df[selected], errors="coerce").dropna()
        if not selected_values.empty:
            up_days = int((selected_values > 0).sum())
            down_days = int((selected_values < 0).sum())
            mean_return = float(selected_values.mean())
            peak_idx = selected_values.abs().idxmax()
            peak_day = str(forecast_df.loc[peak_idx, "Forecast Day"])
            peak_return = float(selected_values.loc[peak_idx])
            direction = "positive" if mean_return > 0 else "negative" if mean_return < 0 else "neutral"
            explanation = (
                f"For {selected}, the selected {model} model forecasts an average daily return of {mean_return:.4f}%, "
                f"giving a {direction} average direction. It predicts positive returns on {up_days} day(s) "
                f"and negative returns on {down_days} day(s). The largest absolute forecast is {peak_return:.4f}% "
                f"on {peak_day}. Actual market returns may differ from these estimates."
            )
            show_interpretation("LIVE INTERPRETATION — SELECTED MODEL AND INSTRUMENT", explanation)

        st.markdown("### FORECAST DATA")
        st.dataframe(
            forecast_df[["Forecast Day", selected]],
            use_container_width=True,
            hide_index=True
        )
        show_interpretation("FORECAST TABLE — SELECTED INSTRUMENT",
            explanation)

    if not price_comparison.empty:
        st.markdown("### BANK NIFTY — PREDICTED PRICE COMPARISON")

        fig2 = go.Figure()

        fig2.add_trace(go.Scatter(
            x=price_comparison["Day"],
            y=price_comparison["LSTM_Predicted_Price"],
            mode="lines+markers",
            name="LSTM"
        ))

        fig2.add_trace(go.Scatter(
            x=price_comparison["Day"],
            y=price_comparison["GRU_Predicted_Price"],
            mode="lines+markers",
            name="GRU"
        ))

        fig2.update_layout(
            template="plotly_dark",
            yaxis_title="Predicted Price"
        )

        st.plotly_chart(fig2, use_container_width=True)
        show_interpretation("PREDICTED PRICE COMPARISON",
            price_comparison_interpretation(price_comparison))

# --------------------------------------------------
# VOLATILITY SCANNER
# --------------------------------------------------

elif page == "Volatility Scanner":

    st.subheader("◈ VOLATILITY SCANNER")

    if not integrated.empty:
        st.markdown("### Integrated Five-Day Volatility Forecast")

        fig = px.bar(
            integrated,
            x="Day",
            y="GARCH_Volatility_%",
            color="Risk_Category",
            template="plotly_dark",
            title="Annualised GARCH Volatility Forecast"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            integrated[[
                "Day", "GARCH_Volatility_%",
                "Average_Return_%", "Risk_Category"
            ]].round(4),
            use_container_width=True,
            hide_index=True
        )
        show_interpretation("INTEGRATED VOLATILITY FORECAST",
            volatility_interpretation(integrated))

    if not garch.empty:
        st.markdown("### Separate GARCH Model Output")
        st.caption(
            "This is the standalone GARCH CSV output. "
            "It is displayed separately because it differs from "
            "the integrated forecast."
        )
        st.dataframe(garch, use_container_width=True, hide_index=True)
        garch_numeric = garch.select_dtypes(include="number")
        garch_details = (
            " Numeric columns: " + "; ".join(
                f"{col} ranges from {garch_numeric[col].min():.4f} to {garch_numeric[col].max():.4f}"
                for col in garch_numeric.columns if garch_numeric[col].notna().any()
            ) + "."
        ) if not garch_numeric.empty else ""
        show_interpretation("STANDALONE GARCH OUTPUT",
            f"The standalone GARCH table contains {len(garch):,} row(s) and {len(garch.columns)} column(s)." +
            garch_details +
            " Read each field using its stated unit (for example, variance and volatility are not interchangeable). "
            "This is a separate model run from the integrated forecast, so do not combine the two outputs without checking their dates, units and model parameters.")

# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

elif page == "Model Comparison":

    st.subheader("◈ MODEL PERFORMANCE ANALYTICS")

    if not var_metrics.empty:
        ticker = st.selectbox(
            "Select Instrument",
            var_metrics["Ticker"].unique()
        )

        selected_metrics = var_metrics[
            var_metrics["Ticker"] == ticker
        ]

        st.markdown("### VAR MODEL COMPARISON")

        fig = px.bar(
            selected_metrics,
            x="Model",
            y=["MAE", "RMSE"],
            barmode="group",
            template="plotly_dark"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            selected_metrics,
            use_container_width=True,
            hide_index=True
        )
        show_interpretation("VAR MODEL COMPARISON",
            var_interpretation(selected_metrics, ticker))

    st.markdown("### LSTM VS GRU")

    st.info(
        "LSTM test MAE: 0.011813 | "
        "GRU test MAE: 0.011832 | "
        "LSTM test RMSE: 0.016524 | "
        "GRU test RMSE: 0.016546 | "
        "LSTM directional accuracy: 49.73% | "
        "GRU directional accuracy: 49.69%"
    )
    show_interpretation("LSTM VS GRU — TEST RESULTS",
        "The figures shown above are pooled test-set results. " +
        "LSTM test MAE is 0.011813 versus GRU 0.011832; LSTM RMSE is 0.016524 versus GRU 0.016546. " +
        "Directional accuracy is 49.73% for LSTM and 49.69% for GRU. " +
        "Both models are marginally worse than the zero-return benchmark (MAE 0.011791; RMSE 0.016512), "
        "so their pooled test results do not demonstrate a meaningful improvement over predicting zero return. "
        "These metrics assess historical test performance, not certainty about future forecasts.")


# --------------------------------------------------
# ACTUAL VS PREDICTED PERFORMANCE
# --------------------------------------------------

elif page == "Actual vs Predicted":

    st.subheader("◈ ACTUAL VS PREDICTED PERFORMANCE")
    st.caption("Historical test metrics and the current five-day model price projections.")

    st.markdown("### HISTORICAL OUT-OF-SAMPLE MODEL PERFORMANCE")
    st.info(
        "The dashboard data package contains pooled test-set metrics, but does not contain "
        "the timestamp-aligned actual-versus-predicted test observations. Therefore, the "
        "metrics below are shown as historical evaluation results, while the chart below "
        "shows future model projections against the latest available price baseline."
    )

    perf = pd.DataFrame([
        {"Model": "Zero-return benchmark", "MAE": 0.011791, "RMSE": 0.016512, "Directional Accuracy (%)": None},
        {"Model": "LSTM", "MAE": 0.011813, "RMSE": 0.016524, "Directional Accuracy (%)": 49.73},
        {"Model": "GRU", "MAE": 0.011832, "RMSE": 0.016546, "Directional Accuracy (%)": 49.69},
    ])
    p1, p2, p3 = st.columns(3)
    p1.metric("LSTM TEST MAE", "0.011813")
    p2.metric("GRU TEST MAE", "0.011832")
    p3.metric("ZERO-RETURN MAE", "0.011791")
    st.dataframe(perf, use_container_width=True, hide_index=True)
    best_mae = perf.loc[perf["MAE"].idxmin(), "Model"]
    show_interpretation(
        "HISTORICAL TEST PERFORMANCE",
        f"The lowest pooled test MAE belongs to the {best_mae} ({perf['MAE'].min():.6f}). "
        "Both deep-learning models have slightly higher pooled MAE and RMSE than the zero-return benchmark. "
        "This means the current test results do not establish that LSTM or GRU improves pooled return prediction "
        "over the simple benchmark. These are historical test metrics, not live performance."
    )

    st.markdown("### FIVE-DAY PRICE PROJECTION — CURRENT PRICE VS MODEL ESTIMATES")
    if not price_comparison.empty:
        pc = price_comparison.copy()
        required = {"Day", "Current_Price", "LSTM_Predicted_Price", "GRU_Predicted_Price"}
        if required.issubset(pc.columns):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=pc["Day"], y=pc["Current_Price"], mode="lines+markers",
                                     name="Latest price baseline", line=dict(dash="dash")))
            fig.add_trace(go.Scatter(x=pc["Day"], y=pc["LSTM_Predicted_Price"], mode="lines+markers",
                                     name="LSTM projected price"))
            fig.add_trace(go.Scatter(x=pc["Day"], y=pc["GRU_Predicted_Price"], mode="lines+markers",
                                     name="GRU projected price"))
            fig.update_layout(template="plotly_dark", yaxis_title="Index level / price",
                              title="Bank Nifty: baseline and model projections")
            st.plotly_chart(fig, use_container_width=True)
            last = pc.iloc[-1]
            base = float(pc["Current_Price"].iloc[0])
            lret = (float(last["LSTM_Predicted_Price"]) / base - 1) * 100
            gret = (float(last["GRU_Predicted_Price"]) / base - 1) * 100
            show_interpretation(
                "LIVE PROJECTION INTERPRETATION",
                f"By {last['Day']}, LSTM projects {lret:+.3f}% from the current-price baseline, "
                f"while GRU projects {gret:+.3f}%. The difference between their projected prices is "
                f"{abs(float(last['LSTM_Predicted_Price']) - float(last['GRU_Predicted_Price'])):,.2f}. "
                "These are forecasts, not actual future prices."
            )
        else:
            st.warning("The price comparison file is missing one or more required columns.")
    else:
        st.warning("Price projection data is not available.")


# --------------------------------------------------
# RISK ANALYTICS CENTRE
# --------------------------------------------------

elif page == "Risk Analytics Centre":

    st.subheader("◈ RISK ANALYTICS CENTRE")
    st.caption("Historical downside risk, return variability and drawdown for the selected instrument.")

    if not returns.empty:
        risk_tickers = [c for c in returns.columns if c != "Date"]
        risk_ticker = st.selectbox("Select instrument for risk analysis", risk_tickers, key="risk_ticker")
        r = pd.to_numeric(returns[risk_ticker], errors="coerce").dropna()
        if len(r) > 10:
            confidence = st.select_slider("VaR confidence level", options=[0.90, 0.95, 0.99], value=0.95,
                                          format_func=lambda x: f"{x:.0%}")
            q = float(r.quantile(1 - confidence))
            var_loss = max(0.0, -q * 100)
            tail = r[r <= q]
            cvar_loss = max(0.0, -float(tail.mean()) * 100) if not tail.empty else var_loss
            daily_vol = float(r.std())
            annual_vol = daily_vol * (252 ** 0.5) * 100
            annual_return = float(r.mean()) * 252 * 100
            sharpe = (float(r.mean()) / daily_vol * (252 ** 0.5)) if daily_vol > 0 else float("nan")

            wealth = __import__("numpy").exp(r.cumsum())
            drawdown = wealth / wealth.cummax() - 1
            max_dd = float(drawdown.min()) * 100

            a, b, c, d = st.columns(4)
            a.metric(f"Historical VaR ({confidence:.0%})", f"{var_loss:.2f}%")
            b.metric(f"Historical CVaR ({confidence:.0%})", f"{cvar_loss:.2f}%")
            c.metric("Annualised Volatility", f"{annual_vol:.2f}%")
            d.metric("Maximum Drawdown", f"{max_dd:.2f}%")

            st.markdown("### DRAWDOWN HISTORY")
            dd_df = pd.DataFrame({"Drawdown (%)": drawdown * 100})
            if "Date" in returns.columns:
                dd_df["Date"] = pd.to_datetime(returns.loc[r.index, "Date"], errors="coerce").values
                fig = px.area(dd_df, x="Date", y="Drawdown (%)", title=f"{risk_ticker} — Historical Drawdown",
                              template="plotly_dark")
            else:
                fig = px.area(dd_df, y="Drawdown (%)", title=f"{risk_ticker} — Historical Drawdown",
                              template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("### RETURN DISTRIBUTION AND DOWNSIDE THRESHOLD")
            hist = px.histogram(x=r * 100, nbins=60, title=f"{risk_ticker} daily returns with VaR threshold",
                                labels={"x": "Daily return (%)"}, template="plotly_dark")
            hist.add_vline(x=q * 100, line_dash="dash", annotation_text=f"VaR threshold {q*100:.2f}%")
            st.plotly_chart(hist, use_container_width=True)

            show_interpretation(
                "RISK METRICS — HOW TO READ THEM",
                f"For {risk_ticker}, historical {confidence:.0%} one-day VaR is {var_loss:.2f}%: "
                f"under the historical-return method, {confidence:.0%} of observed daily returns were above "
                f"the {q*100:.2f}% return threshold. CVaR is {cvar_loss:.2f}%, the average loss magnitude "
                f"within observations beyond that threshold. Annualised historical volatility is {annual_vol:.2f}%, "
                f"annualised mean-return Sharpe ratio (zero risk-free-rate approximation) is {sharpe:.2f}, "
                f"and maximum historical drawdown is {max_dd:.2f}%. These are historical estimates, not guarantees."
            )
        else:
            st.warning("There are not enough valid return observations for risk calculations.")
    else:
        st.warning("Historical return data is unavailable.")


# --------------------------------------------------
# MARKET SENTIMENT INDICATOR
# --------------------------------------------------

elif page == "Market Sentiment":

    st.subheader("◈ MARKET SENTIMENT INDICATOR")
    st.caption("A transparent model-based summary of the current five-day forecast, model agreement and forecast volatility.")

    if not integrated.empty:
        f = integrated.copy()
        avg = pd.to_numeric(f.get("Average_Return_%"), errors="coerce").dropna()
        l = pd.to_numeric(f.get("LSTM_Return_%"), errors="coerce")
        g = pd.to_numeric(f.get("GRU_Return_%"), errors="coerce")
        vol = pd.to_numeric(f.get("GARCH_Volatility_%"), errors="coerce").dropna()

        mean_forecast = float(avg.mean()) if not avg.empty else 0.0
        valid = f[["LSTM_Return_%", "GRU_Return_%"]].apply(pd.to_numeric, errors="coerce").dropna()
        agreement = float(((valid["LSTM_Return_%"] * valid["GRU_Return_%"]) > 0).mean()) if not valid.empty else 0.5
        mean_vol = float(vol.mean()) if not vol.empty else float("nan")

        # Heuristic score: direction contributes up to 20 points; model agreement up to 15.
        score = 50 + 20 * __import__("math").tanh(mean_forecast / 0.05) + 30 * (agreement - 0.5)
        score = max(0, min(100, score))
        sentiment = "BULLISH" if score >= 60 else "BEARISH" if score <= 40 else "NEUTRAL"
        sentiment_color = "success" if sentiment == "BULLISH" else "error" if sentiment == "BEARISH" else "info"

        s1, s2, s3 = st.columns(3)
        s1.metric("SENTIMENT SCORE", f"{score:.1f}/100")
        s2.metric("MARKET SIGNAL", sentiment)
        s3.metric("MODEL DIRECTION AGREEMENT", f"{agreement*100:.1f}%")
        st.progress(int(score))
        st.markdown("### FIVE-DAY FORECAST SIGNALS")
        st.dataframe(f[[c for c in ["Day", "LSTM_Return_%", "GRU_Return_%", "Average_Return_%",
                                    "GARCH_Volatility_%", "Forecast_Direction", "Risk_Category"] if c in f.columns]].round(4),
                     use_container_width=True, hide_index=True)
        show_interpretation(
            "HOW JARVIS CALCULATES SENTIMENT",
            f"The sentiment score is a heuristic summary, not an independently trained sentiment model. "
            f"It starts at 50, adjusts by up to 20 points for the mean combined forecast ({mean_forecast:+.4f}%), "
            f"and by up to 15 points in either direction based on LSTM/GRU directional agreement "
            f"({agreement*100:.1f}%). The resulting score is {score:.1f}/100 ({sentiment}). "
            f"Mean forecast annualised volatility over the displayed horizon is {mean_vol:.2f}% "
            "where available. A bullish label means the model-based signal is positive under this scoring rule; "
            "it does not predict certainty or constitute a trading recommendation."
        )
    else:
        st.warning("Integrated forecast data is unavailable.")


# --------------------------------------------------
# MARKET STRESS TESTING
# --------------------------------------------------

elif page == "Market Stress Testing":

    st.subheader("◈ MARKET STRESS TESTING")
    st.caption("Explore hypothetical price shocks. These are user-defined scenarios, not forecasts.")

    if not prices.empty:
        stress_tickers = [c for c in prices.columns if c != "Date"]
        instrument = st.selectbox("Select instrument", stress_tickers, key="stress_ticker")
        latest_valid = prices[["Date", instrument]].dropna()
        if not latest_valid.empty:
            latest_price = float(latest_valid[instrument].iloc[-1])
            latest_date = pd.to_datetime(latest_valid["Date"].iloc[-1]).date()
            shock = st.slider("Hypothetical price shock (%)", min_value=-30.0, max_value=20.0,
                              value=-10.0, step=0.5)
            stressed_price = latest_price * (1 + shock / 100)
            change = stressed_price - latest_price

            x1, x2, x3 = st.columns(3)
            x1.metric("LATEST AVAILABLE PRICE", f"{latest_price:,.2f}")
            x2.metric("STRESSED PRICE", f"{stressed_price:,.2f}", f"{change:+,.2f}")
            x3.metric("SCENARIO SHOCK", f"{shock:+.1f}%")

            scenarios = pd.DataFrame({
                "Scenario": ["Severe crash", "Moderate correction", "User-defined", "Positive shock"],
                "Shock (%)": [-20.0, -10.0, shock, 10.0]
            })
            scenarios["Stressed Price"] = latest_price * (1 + scenarios["Shock (%)"] / 100)
            fig = px.bar(scenarios, x="Scenario", y="Stressed Price", color="Shock (%)",
                         title=f"{instrument} — Hypothetical price scenarios",
                         template="plotly_dark", color_continuous_scale="RdYlGn")
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("### HISTORICAL TAIL-EVENT CONTEXT")
            if not returns.empty and instrument in returns.columns:
                rr = pd.to_numeric(returns[instrument], errors="coerce").dropna()
                worst_day = float(rr.min() * 100)
                best_day = float(rr.max() * 100)
                worst_five = (float(__import__("numpy").exp(rr.rolling(5).sum()).min()) - 1) * 100
                c1, c2, c3 = st.columns(3)
                c1.metric("WORST HISTORICAL DAY", f"{worst_day:.2f}%")
                c2.metric("BEST HISTORICAL DAY", f"{best_day:.2f}%")
                c3.metric("WORST HISTORICAL 5-DAY PERIOD", f"{worst_five:.2f}%")
                show_interpretation(
                    "STRESS SCENARIO INTERPRETATION",
                    f"The selected scenario applies a {shock:+.1f}% instantaneous shock to the latest available "
                    f"{instrument} value ({latest_price:,.2f}, dated {latest_date}). The resulting hypothetical "
                    f"level is {stressed_price:,.2f}, a change of {change:+,.2f}. For historical context, the worst "
                    f"single-day return in the loaded sample was {worst_day:.2f}% and the worst rolling five-day "
                    f"compound return was {worst_five:.2f}%. The scenario is a sensitivity exercise and does not "
                    "estimate the probability of that shock."
                )
        else:
            st.warning("No valid price observation is available for the selected instrument.")
    else:
        st.warning("Price history is unavailable.")



# --------------------------------------------------
# PYTHON ANALYSIS & METHODOLOGY
# --------------------------------------------------

elif page == "Python Analysis & Methodology":

    st.subheader("◈ PYTHON ANALYSIS & METHODOLOGY")
    st.caption(
        "A visual walkthrough of the complete research workflow — from data collection "
        "and statistical modelling to deep learning, evaluation and AI-powered reporting."
    )

    st.markdown("""
    <div style='background:linear-gradient(120deg,#142333,#101722);
                border-left:3px solid #00D9FF;border-radius:9px;
                padding:14px 17px;margin-bottom:18px;'>
      <div style='color:#00D9FF;font-weight:700;letter-spacing:1px;font-size:12px;'>
        PROJECT OBJECTIVE
      </div>
      <div style='color:#D8E1ED;line-height:1.65;margin-top:6px;'>
        To analyse the interconnected behaviour of Bank Nifty and its constituent stocks,
        forecast short-term returns, estimate market volatility and convert model outputs
        into interpretable financial alerts.
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Overview cards
    instruments = [c for c in prices.columns if c != "Date"] if not prices.empty else []
    observations = len(returns) if not returns.empty else 0
    first_date = returns["Date"].min().strftime("%d %b %Y") if not returns.empty and "Date" in returns.columns else "N/A"
    last_date = returns["Date"].max().strftime("%d %b %Y") if not returns.empty and "Date" in returns.columns else "N/A"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("INSTRUMENTS", f"{len(instruments)}")
    m2.metric("RETURN OBSERVATIONS", f"{observations:,}")
    m3.metric("DATA START", first_date)
    m4.metric("DATA END", last_date)

    st.markdown("### END-TO-END PYTHON WORKFLOW")
    workflow = [
        ("01", "Data Collection", "Retrieved historical daily market data for Bank Nifty and 14 banking constituents using Yahoo Finance."),
        ("02", "Data Cleaning & Preparation", "Aligned instruments on common dates, handled missing observations, calculated log returns and prepared chronological datasets."),
        ("03", "Exploratory Data Analysis", "Studied price trends, return distributions, volatility patterns and cross-instrument correlations."),
        ("04", "Stationarity Testing", "Applied Augmented Dickey-Fuller tests to price levels and return series."),
        ("05", "VAR Modelling", "Estimated multivariate VAR models, selected lag orders and examined stability and residual diagnostics."),
        ("06", "GARCH Modelling", "Estimated conditional volatility using a GARCH(1,1) model with Student-t innovations and generated volatility forecasts."),
        ("07", "LSTM & GRU Modelling", "Created 60-day input sequences, trained recurrent neural networks and generated five-day forecasts."),
        ("08", "Model Evaluation", "Compared forecasts using MAE, RMSE and directional accuracy, including a zero-return benchmark."),
        ("09", "Integrated Forecast & Alerts", "Combined LSTM, GRU and GARCH outputs and applied deterministic rules to flag model disagreement and risk."),
        ("10", "AI Automation & Reporting", "Sent structured Python outputs through n8n to Gemini for natural-language interpretation and automated email reporting.")
    ]
    for n, title, desc in workflow:
        with st.container(border=True):
            a, b = st.columns([0.08, 0.92])
            a.markdown(f"### `{n}`")
            b.markdown(f"**{title}**")
            b.caption(desc)

    st.markdown("### VISUAL EVIDENCE FROM THE ANALYSIS")

    # Coverage visual
    if not prices.empty:
        st.markdown("#### 1. Historical price coverage")
        price_cols = [c for c in prices.columns if c != "Date"]
        coverage_rows = []
        for ticker in price_cols:
            vals = pd.to_numeric(prices[ticker], errors="coerce").dropna()
            coverage_rows.append({
                "Instrument": ticker,
                "Available observations": int(vals.shape[0]),
                "First available date": prices.loc[vals.index[0], "Date"] if len(vals) and "Date" in prices.columns else None,
                "Last available date": prices.loc[vals.index[-1], "Date"] if len(vals) and "Date" in prices.columns else None
            })
        coverage_df = pd.DataFrame(coverage_rows)
        fig = px.bar(coverage_df, x="Instrument", y="Available observations",
                     title="Available adjusted-price observations by instrument",
                     template="plotly_dark")
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
        show_interpretation(
            "DATA COVERAGE",
            f"The loaded price matrix contains {len(price_cols)} instruments. "
            f"Observation counts differ across instruments because their historical coverage differs. "
            f"The multivariate analysis uses the common aligned return dataset ({observations:,} observations, "
            f"{first_date} to {last_date}) so that the model compares instruments over matching dates."
        )

    # EDA: price and return
    if not prices.empty and "^NSEBANK" in prices.columns:
        st.markdown("#### 2. Bank Nifty historical price trend")
        fig = px.line(prices, x="Date", y="^NSEBANK",
                      title="Bank Nifty adjusted closing price",
                      template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
        show_interpretation("PRICE TREND",
            price_interpretation(prices, "^NSEBANK", "Bank Nifty"))

    if not returns.empty and "^NSEBANK" in returns.columns:
        st.markdown("#### 3. Bank Nifty daily return distribution")
        bank_returns = pd.to_numeric(returns["^NSEBANK"], errors="coerce").dropna() * 100
        fig = px.histogram(x=bank_returns, nbins=60,
                           labels={"x": "Daily log return (%)"},
                           title="Distribution of Bank Nifty daily log returns",
                           template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
        show_interpretation("RETURN DISTRIBUTION",
            return_distribution_interpretation(returns, "^NSEBANK"))

    if not correlation.empty:
        st.markdown("#### 4. Cross-instrument correlation")
        corr = correlation.copy()
        if "Unnamed: 0" in corr.columns:
            corr = corr.set_index("Unnamed: 0")
        corr = corr.apply(pd.to_numeric, errors="coerce")
        fig = px.imshow(corr, text_auto=".2f", aspect="auto",
                        color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title="Correlation matrix of daily returns",
                        template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
        show_interpretation("CORRELATION ANALYSIS",
            "The heatmap shows the strength and direction of linear co-movement between daily returns. "
            "Values closer to +1 indicate stronger positive co-movement; values near -1 indicate inverse "
            "movement; values near zero indicate weaker linear association. Correlation does not establish causation.")

    # Stationarity results
    st.markdown("#### 5. Stationarity testing — ADF")
    adf_path = load_csv("adf_results.csv")
    if not adf_path.empty:
        st.dataframe(adf_path, use_container_width=True, hide_index=True)
        if {"Ticker", "Price_P_Value", "Return_P_Value"}.issubset(adf_path.columns):
            adf_plot = adf_path[["Ticker", "Price_P_Value", "Return_P_Value"]].melt(
                id_vars="Ticker", var_name="Series", value_name="ADF p-value")
            fig = px.bar(adf_plot, x="Ticker", y="ADF p-value", color="Series",
                         barmode="group", title="ADF p-values: price levels vs returns",
                         template="plotly_dark")
            fig.add_hline(y=0.05, line_dash="dash", annotation_text="5% significance threshold")
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
            show_interpretation("ADF TEST",
                "The ADF null hypothesis is that a series contains a unit root. A p-value below 0.05 "
                "provides evidence against the unit-root null at the 5% level. The project found price levels "
                "to be non-stationary and daily returns to be stationary. The return series were therefore "
                "used for the return-based multivariate modelling.")
    else:
        st.info("ADF results file is not present in the loaded dataset package.")

    # VAR
    st.markdown("#### 6. VAR model comparison")
    if not var_metrics.empty:
        vm = var_metrics.copy()
        if {"Ticker", "Model", "MAE", "RMSE"}.issubset(vm.columns):
            tickers_var = sorted(vm["Ticker"].dropna().unique().tolist())
            chosen_var = st.selectbox("Instrument for VAR diagnostic comparison",
                                      tickers_var,
                                      index=tickers_var.index("^NSEBANK") if "^NSEBANK" in tickers_var else 0,
                                      key="method_var_ticker")
            vplot = vm[vm["Ticker"] == chosen_var].melt(
                id_vars=["Model"], value_vars=["MAE", "RMSE"],
                var_name="Metric", value_name="Error")
            fig = px.bar(vplot, x="Model", y="Error", color="Metric", barmode="group",
                         title=f"VAR(1) vs VAR(2) — {chosen_var}",
                         template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(vm[vm["Ticker"] == chosen_var], use_container_width=True, hide_index=True)
            show_interpretation("VAR RESULTS",
                "MAE and RMSE measure forecast error; lower values indicate smaller errors. "
                "Directional accuracy measures how often the predicted return direction matched the observed direction. "
                "The model with the lowest information criterion is not necessarily the one with the lowest "
                "out-of-sample forecast error. Residual diagnostics should also be considered.")
    else:
        st.info("VAR metrics file is not available.")

    # GARCH
    st.markdown("#### 7. GARCH volatility forecast")
    if not garch.empty:
        gcols = [c for c in ["Forecast_Day", "Annualised_Volatility_Percent",
                             "Daily_Volatility_Percent"] if c in garch.columns]
        st.dataframe(garch[gcols] if gcols else garch, use_container_width=True, hide_index=True)
        if "Annualised_Volatility_Percent" in garch.columns:
            fig = px.line(garch, x="Forecast_Day", y="Annualised_Volatility_Percent",
                          markers=True, title="Standalone GARCH annualised volatility forecast",
                          template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
            vals = pd.to_numeric(garch["Annualised_Volatility_Percent"], errors="coerce").dropna()
            if not vals.empty:
                show_interpretation("GARCH OUTPUT",
                    f"The standalone GARCH forecast ranges from {vals.iloc[0]:.2f}% to {vals.iloc[-1]:.2f}% "
                    "annualised volatility over the displayed forecast horizon. GARCH models time-varying "
                    "conditional variance; this is a volatility estimate, not a directional price prediction.")

    # LSTM and GRU forecasts
    st.markdown("#### 8. LSTM and GRU forecast outputs")
    if not lstm.empty and not gru.empty:
        ticker_choices = [c for c in lstm.columns if c != "Unnamed: 0"]
        if ticker_choices:
            neural_ticker = st.selectbox("Instrument for neural-network forecast visualisation",
                                         ticker_choices,
                                         index=ticker_choices.index("^NSEBANK") if "^NSEBANK" in ticker_choices else 0,
                                         key="method_neural_ticker")
            lf = pd.to_numeric(lstm[neural_ticker], errors="coerce")
            gf = pd.to_numeric(gru[neural_ticker], errors="coerce")
            days = lstm["Unnamed: 0"] if "Unnamed: 0" in lstm.columns else range(len(lf))
            neural_df = pd.DataFrame({"Forecast Day": days, "LSTM": lf, "GRU": gf})
            neural_long = neural_df.melt(id_vars="Forecast Day", var_name="Model", value_name="Forecast return (%)")
            fig = px.line(neural_long, x="Forecast Day", y="Forecast return (%)", color="Model",
                          markers=True, title=f"LSTM vs GRU return forecasts — {neural_ticker}",
                          template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
            show_interpretation("NEURAL NETWORK OUTPUT",
                "LSTM and GRU use sequences of prior observations to learn temporal patterns. "
                "The plotted values are model forecast outputs for the selected instrument. "
                "Differences between the lines indicate model disagreement; close forecasts indicate stronger "
                "directional or magnitude agreement, but do not guarantee accuracy.")

    # Model evaluation
    st.markdown("#### 9. Model evaluation and benchmark")
    evaluation = pd.DataFrame([
        {"Model": "Zero-return benchmark", "Pooled test MAE": 0.011791, "Pooled test RMSE": 0.016512},
        {"Model": "LSTM", "Pooled test MAE": 0.011813, "Pooled test RMSE": 0.016524},
        {"Model": "GRU", "Pooled test MAE": 0.011832, "Pooled test RMSE": 0.016546}
    ])
    fig = px.bar(evaluation.melt(id_vars="Model", var_name="Metric", value_name="Error"),
                 x="Model", y="Error", color="Metric", barmode="group",
                 title="Pooled test-set error comparison",
                 template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(evaluation, use_container_width=True, hide_index=True)
    show_interpretation("EVALUATION TAKEAWAY",
        "On pooled test observations, the zero-return benchmark has marginally lower MAE and RMSE than "
        "the LSTM and GRU results shown here. This is an important baseline finding: model complexity alone "
        "does not guarantee improved predictive performance. Bank Nifty-only results are slightly different "
        "and should be interpreted separately from pooled results.")

    # Integrated forecast and alerts
    st.markdown("#### 10. Integrated forecast and financial alerts")
    if not integrated.empty:
        display_cols = [c for c in ["Day", "LSTM_Return_%", "GRU_Return_%",
                                    "GARCH_Volatility_%", "Average_Return_%",
                                    "Forecast_Direction", "Risk_Category"] if c in integrated.columns]
        st.dataframe(integrated[display_cols].round(4), use_container_width=True, hide_index=True)
        if {"Day", "LSTM_Return_%", "GRU_Return_%", "Average_Return_%"}.issubset(integrated.columns):
            idf = integrated.melt(id_vars="Day",
                                  value_vars=["LSTM_Return_%", "GRU_Return_%", "Average_Return_%"],
                                  var_name="Forecast series", value_name="Return (%)")
            fig = px.bar(idf, x="Day", y="Return (%)", color="Forecast series", barmode="group",
                         title="Integrated five-day return forecasts",
                         template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
        show_interpretation("INTEGRATION LOGIC",
            "LSTM and GRU provide return forecasts, while GARCH provides a volatility estimate. "
            "The average-return column summarises the two neural-network return estimates. "
            "Alert rules then flag directional disagreement, magnitude deviation and risk category. "
            "The AI layer explains structured outputs; it does not replace or modify the numerical model results.")

    if not alerts.empty:
        st.markdown("#### Financial alert output")
        alert_cols = [c for c in ["Day", "Forecast_Direction", "Risk_Category",
                                  "Directional_Disagreement", "Magnitude_Disagreement",
                                  "Final_Alert"] if c in alerts.columns]
        st.dataframe(alerts[alert_cols] if alert_cols else alerts,
                     use_container_width=True, hide_index=True)

    # Code examples
    st.markdown("### PYTHON CODE — CORE RESEARCH LOGIC")
    st.caption("Expandable code examples for the main stages of the analysis.")
    code_examples = [
        ("1. Data collection — Yahoo Finance",
         """import yfinance as yf
tickers = ["^NSEBANK", "HDFCBANK.NS", "ICICIBANK.NS",
           "SBIN.NS", "KOTAKBANK.NS", "AXISBANK.NS"]
raw = yf.download(tickers, period="max", auto_adjust=True)
prices = raw["Close"]"""),
        ("2. Data preparation — common dates and log returns",
         """prices = prices.sort_index()
common_prices = prices.dropna()
log_returns = np.log(common_prices / common_prices.shift(1)).dropna()

# Chronological train / validation / test split
n = len(log_returns)
train = log_returns.iloc[:int(n * 0.70)]
validation = log_returns.iloc[int(n * 0.70):int(n * 0.85)]
test = log_returns.iloc[int(n * 0.85):]"""),
        ("3. EDA — correlation and return distribution",
         """import seaborn as sns
import matplotlib.pyplot as plt

sns.heatmap(log_returns.corr(), cmap="coolwarm",
            center=0, annot=False)
plt.title("Daily return correlation matrix")
plt.show()"""),
        ("4. Stationarity — Augmented Dickey-Fuller",
         """from statsmodels.tsa.stattools import adfuller

for ticker in log_returns.columns:
    statistic, p_value, *_ = adfuller(log_returns[ticker].dropna())
    print(ticker, statistic, p_value,
          "Stationary" if p_value < 0.05 else "Non-stationary")"""),
        ("5. VAR — lag selection and estimation",
         """from statsmodels.tsa.api import VAR

var_model = VAR(train)
lag_selection = var_model.select_order(maxlags=10)
var_fit = var_model.fit(2)  # selected lag example
forecast = var_fit.forecast(train.values[-var_fit.k_ar:], steps=5)"""),
        ("6. GARCH — conditional volatility",
         """from arch import arch_model

series = (log_returns["^NSEBANK"] * 100).dropna()
model = arch_model(series, mean="Constant", vol="GARCH",
                   p=1, q=1, dist="StudentsT")
garch_fit = model.fit(disp="off")
vol_forecast = garch_fit.forecast(horizon=5)"""),
        ("7. LSTM / GRU — sequence modelling",
         """# X contains 60 past trading days; y contains next 5 days
model = Sequential([
    LSTM(64, return_sequences=True,
         input_shape=(60, number_of_features)),
    LSTM(32),
    Dense(5 * number_of_features)
])
model.compile(optimizer="adam", loss="mse")
model.fit(X_train, y_train, validation_data=(X_val, y_val),
          epochs=50, batch_size=32)"""),
        ("8. Evaluation — MAE and RMSE",
         """from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
directional_accuracy = np.mean(
    np.sign(y_true) == np.sign(y_pred)
) * 100"""),
        ("9. Integrated forecast and deterministic alerts",
         """average_return = (lstm_return + gru_return) / 2
model_disagreement = abs(lstm_return - gru_return)
directional_disagreement = (
    np.sign(lstm_return) != np.sign(gru_return)
)
final_alert = "REVIEW" if directional_disagreement else "MODEL AGREEMENT" """),
        ("10. AI automation — structured payload",
         """payload = {
    "forecast": integrated_forecast,
    "alerts": financial_alerts
}
# Send payload to the n8n webhook.
# n8n passes structured results to Gemini for explanation
# and can deliver the generated report through Gmail.""")
    ]
    for title, snippet in code_examples:
        with st.expander(title):
            st.code(snippet, language="python")

    st.markdown("### MODEL DESIGN AND IMPORTANT LIMITATIONS")
    st.warning(
        "The common complete-case multivariate dataset covers approximately 2017-07-12 to 2026-12-16 "
        "(2,322 daily return observations), although some individual instruments have longer histories. "
        "The pooled test results shown above are slightly weaker than the zero-return benchmark. "
        "VAR residual diagnostics indicated remaining autocorrelation and non-normality. "
        "The stress-testing section uses hypothetical shocks, not probability-calibrated forecasts. "
        "All forecasts and risk statistics are research estimates, not investment advice."
    )
    show_interpretation(
        "REPRODUCIBILITY NOTE",
        "The code panels show the core logic used in the research workflow in readable form. "
        "They are explanatory examples and may require the original notebook's exact preprocessing, "
        "hyperparameters, package versions and file paths to reproduce every saved result exactly. "
        "The charts and tables on this page are rendered from the dashboard's loaded project datasets."
    )


# --------------------------------------------------
# ALERT CENTRE
# --------------------------------------------------

elif page == "Alert Centre":

    st.subheader("◈ FINANCIAL ALERT CENTRE")

    if not alerts.empty:

        risk_options = ["All"] + list(
            alerts["Risk_Category"].dropna().unique()
        )

        selected_risk = st.selectbox(
            "Filter by Risk Category",
            risk_options
        )

        filtered_alerts = alerts.copy()

        if selected_risk != "All":
            filtered_alerts = filtered_alerts[
                filtered_alerts["Risk_Category"] == selected_risk
            ]

        st.dataframe(
            filtered_alerts,
            use_container_width=True,
            hide_index=True
        )
        show_interpretation("FILTERED ALERTS",
            alerts_interpretation(filtered_alerts))

        st.markdown("### ALERT SUMMARY")

        c1, c2, c3 = st.columns(3)

        c1.metric("TOTAL ALERTS", len(alerts))

        c2.metric(
            "DIRECTIONAL DISAGREEMENTS",
            int(alerts["Directional_Disagreement"].sum())
        )

        c3.metric(
            "HIGH MODEL DEVIATION",
            int(
                alerts["Final_Alert"].str.contains(
                    "HIGH MODEL DEVIATION",
                    case=False,
                    na=False
                ).sum()
            )
        )
        show_interpretation("ALERT SUMMARY — WHAT THE COUNTS MEAN",
            f"There are {len(alerts)} total alert record(s). "
            f"{int(alerts['Directional_Disagreement'].fillna(False).astype(bool).sum()) if 'Directional_Disagreement' in alerts.columns else 0} "
            "record(s) flag directional disagreement. "
            f"{int(alerts['Final_Alert'].str.contains('HIGH MODEL DEVIATION', case=False, na=False).sum()) if 'Final_Alert' in alerts.columns else 0} "
            "record(s) flag high model deviation. These counts summarise model warnings and should be interpreted alongside the forecast and volatility outputs.")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "J.A.R.V.I.S. | Bank Nifty Multivariate Forecasting System | "
    "Academic Research Dashboard | Forecasts are model estimates, "
    "not investment recommendations."
)
