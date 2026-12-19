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
                    "This chart tracks Bank Nifty's adjusted closing level over the selected dates. An upward slope indicates a historical rise, while a downward slope indicates a decline. Sharp movements highlight periods of stronger market activity. Past performance does not guarantee future direction.")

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

            st.metric(
                "Average Forecast Return",
                f"{integrated['Average_Return_%'].mean():.4f}%"
            )
            show_interpretation("FIVE-DAY FORECAST",
                "The table compares LSTM and GRU return estimates for each forecast day. Positive values indicate predicted gains and negative values indicate predicted losses. Differences between the models indicate forecast uncertainty; these estimates are not guaranteed returns.")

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
        show_interpretation("LIVE MODEL ALERTS",
            "These alerts combine forecast direction, volatility-based risk category and model warnings. Directional disagreement means LSTM and GRU predict opposite return signs. Such days deserve closer review. Risk labels follow the project's predefined thresholds and are not trading signals.")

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
            "This chart shows the selected instrument's historical adjusted-price movement. The overall direction helps identify broad trends, while sudden movements may reflect market-wide or company-specific developments. Price levels alone do not measure risk or explain the cause of a movement.")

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
            show_interpretation("CORRELATION MATRIX",
                "Each cell measures the strength and direction of the linear relationship between two instruments' daily returns. Values near +1 indicate strong positive co-movement, values near -1 indicate opposite movement, and values near 0 indicate weak linear association. Bank Nifty correlations were about 0.834 with ICICI Bank, 0.799 with HDFC Bank and 0.786 with Axis Bank. Correlation does not prove causation.")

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
        show_interpretation("LSTM/GRU RETURN FORECAST",
            "This chart displays the selected model's estimated returns for the selected instrument over the next five trading days. Bars above zero indicate predicted positive returns; bars below zero indicate predicted negative returns. Distance from zero indicates estimated magnitude. Actual returns may differ.")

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
        show_interpretation("INTEGRATED GARCH VOLATILITY",
            "This chart shows annualised volatility estimated for each of the next five trading days. Higher volatility means larger market movements are expected and indicates greater risk. The integrated forecast rises from about 17.89% to 18.21%, below the historical 75th-percentile threshold of approximately 21.29%. This is not a guarantee of calm markets.")

        st.markdown("### FORECAST DATA")
        st.dataframe(
            forecast_df[["Forecast Day", selected]],
            use_container_width=True,
            hide_index=True
        )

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
        show_interpretation("VAR MODEL COMPARISON",
            "The chart compares VAR(1) and VAR(2) using MAE and RMSE for the selected instrument. Lower values indicate smaller forecast errors. RMSE penalises large errors more heavily than MAE. A model may perform better on one metric and not the other, so consider both.")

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

    if not garch.empty:
        st.markdown("### Separate GARCH Model Output")
        st.caption(
            "This is the standalone GARCH CSV output. "
            "It is displayed separately because it differs from "
            "the integrated forecast."
        )
        st.dataframe(garch, use_container_width=True, hide_index=True)
        show_interpretation("STANDALONE GARCH OUTPUT — DATA NOTE",
            "This is the separate standalone GARCH CSV output. It differs from the later integrated forecast and is displayed separately. Treat it as a separate model run; do not combine its values with the integrated series without verifying the source data and model parameters.")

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
        "Across pooled test observations for all 15 instruments and five forecast horizons, LSTM performed marginally better than GRU on MAE, RMSE and directional accuracy. However, both were slightly worse than the zero-return benchmark (MAE 0.011791; RMSE 0.016512), and directional accuracy was close to 50%. This indicates limited predictive improvement; the models should not be described as highly accurate.")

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
            "This table displays alerts matching the selected risk category. Directional disagreement means LSTM and GRU forecast opposite return signs. High model deviation indicates a larger difference between their estimates. These flags identify forecasts for review, not buy or sell recommendations.")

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

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "J.A.R.V.I.S. | Bank Nifty Multivariate Forecasting System | "
    "Academic Research Dashboard | Forecasts are model estimates, "
    "not investment recommendations."
)
