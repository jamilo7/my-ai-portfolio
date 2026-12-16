import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv
from streamlit.errors import StreamlitSecretNotFoundError


APP_DIR = Path(__file__).resolve().parent
REQUIRED_COLUMNS = {
    "date",
    "house_id",
    "kwh_used",
    "ac_hours",
    "occupants",
    "avg_temp_c",
}
NUMERIC_COLUMNS = ["kwh_used", "ac_hours", "occupants", "avg_temp_c"]
MODEL_NAME = "openai/gpt-oss-120b"
GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
TARIFF_SLABS = [
    (100.0, 3.0),
    (200.0, 5.0),
    (300.0, 7.0),
    (float("inf"), 8.5),
]

load_dotenv(APP_DIR / ".env")

st.set_page_config(
    page_title="WattWise | Home energy insights",
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1180px; padding-top: 2rem; }
    [data-testid="stMetric"] {
        background: #f3f7f5; border: 1px solid #e1ebe5;
        padding: 1rem; border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_api_key():
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        return key
    try:
        return str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except (KeyError, StreamlitSecretNotFoundError, FileNotFoundError):
        return ""


def read_and_validate_csv(uploaded_file):
    try:
        frame = pd.read_csv(uploaded_file)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not read this CSV: {exc}") from exc

    if frame.empty:
        raise ValueError("The CSV is empty. Upload a file containing energy usage rows.")

    missing_columns = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing_columns:
        raise ValueError(
            "This CSV is missing required columns: " + ", ".join(missing_columns)
        )

    frame = frame[list(sorted(REQUIRED_COLUMNS))].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    invalid_rows = (
        frame["date"].isna()
        | frame["house_id"].isna()
        | frame[NUMERIC_COLUMNS].isna().any(axis=1)
        | ~np.isfinite(frame[NUMERIC_COLUMNS]).all(axis=1)
        | (frame["kwh_used"] < 0)
        | (frame["ac_hours"] < 0)
        | (frame["occupants"] < 0)
    )
    if invalid_rows.any():
        raise ValueError(
            f"{int(invalid_rows.sum())} row(s) have missing or invalid values. "
            "Check dates, numeric columns, and non-negative usage fields."
        )

    frame["house_id"] = frame["house_id"].astype(str).str.strip()
    if frame["house_id"].eq("").any():
        raise ValueError("Every row must have a non-empty house_id.")
    return frame.sort_values("date").reset_index(drop=True)


def calculate_bill(usage_kwh):
    """Apply the progressive, illustrative per-period slab tariff."""
    remaining = max(float(usage_kwh), 0.0)
    bill = 0.0
    for slab_limit, rate in TARIFF_SLABS:
        slab_usage = min(remaining, slab_limit)
        bill += slab_usage * rate
        remaining -= slab_usage
        if remaining <= 0:
            break
    return bill


def daily_summary(frame):
    return (
        frame.groupby("date", as_index=False)
        .agg(
            daily_kwh=("kwh_used", "sum"),
            avg_temp_c=("avg_temp_c", "mean"),
            avg_ac_hours=("ac_hours", "mean"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )


def build_insight_payload(frame, daily):
    hottest = (
        daily.nlargest(5, "avg_temp_c")
        .assign(date=lambda rows: rows["date"].dt.strftime("%Y-%m-%d"))
        [["date", "daily_kwh", "avg_temp_c"]]
        .round(2)
        .to_dict(orient="records")
    )
    busiest = (
        daily.nlargest(5, "daily_kwh")
        .assign(date=lambda rows: rows["date"].dt.strftime("%Y-%m-%d"))
        [["date", "daily_kwh", "avg_temp_c"]]
        .round(2)
        .to_dict(orient="records")
    )
    temperature_corr = daily["daily_kwh"].corr(daily["avg_temp_c"])
    ac_corr = daily["daily_kwh"].corr(daily["avg_ac_hours"])
    return {
        "period": {
            "start": frame["date"].min().strftime("%Y-%m-%d"),
            "end": frame["date"].max().strftime("%Y-%m-%d"),
            "day_count": int(daily["date"].nunique()),
            "total_kwh": round(float(frame["kwh_used"].sum()), 2),
            "mean_daily_kwh": round(float(daily["daily_kwh"].mean()), 2),
        },
        "correlations": {
            "daily_usage_vs_temperature": (
                round(float(temperature_corr), 3)
                if pd.notna(temperature_corr)
                else None
            ),
            "daily_usage_vs_ac_hours": (
                round(float(ac_corr), 3) if pd.notna(ac_corr) else None
            ),
        },
        "hottest_days": hottest,
        "highest_usage_days": busiest,
    }


def request_insights(payload, api_key, prompt_template):
    prompt = prompt_template.replace(
        "{{USAGE_SUMMARY_JSON}}",
        json.dumps(payload, ensure_ascii=False),
    )
    response = requests.post(
        GROQ_CHAT_COMPLETIONS_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a cautious household energy coach. Follow the "
                        "provided instructions and return only the requested JSON."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        },
        timeout=45,
    )
    response.raise_for_status()
    body = response.json()
    content = body["choices"][0]["message"]["content"]
    result = json.loads(content)
    if not isinstance(result, dict):
        raise ValueError("The AI response was not a JSON object.")

    explanation = result.get("pattern_explanation")
    tips = result.get("tips")
    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError("The AI response is missing its pattern explanation.")
    if not isinstance(tips, list) or len(tips) != 5:
        raise ValueError("The AI response must contain exactly five saving tips.")

    validated_tips = []
    for tip in tips:
        if not isinstance(tip, dict):
            raise ValueError("A saving tip in the AI response has an invalid format.")
        title = tip.get("title")
        action = tip.get("action")
        pattern_link = tip.get("pattern_link")
        reduction_pct = tip.get("reduction_pct")
        if (
            not all(isinstance(value, str) and value.strip()
                    for value in (title, action, pattern_link))
            or isinstance(reduction_pct, bool)
            or not isinstance(reduction_pct, (int, float))
            or not 0 <= reduction_pct <= 30
        ):
            raise ValueError(
                "A saving tip is missing text or has an invalid reduction estimate."
            )
        validated_tips.append(
            {
                "title": title.strip(),
                "action": action.strip(),
                "pattern_link": pattern_link.strip(),
                "reduction_pct": float(reduction_pct),
            }
        )
    return {
        "pattern_explanation": explanation.strip(),
        "tips": validated_tips,
    }


st.title("⚡ WattWise")
st.caption("Understand your household electricity use and explore practical savings.")

uploaded_file = st.file_uploader("Upload an energy usage CSV", type=["csv"])
default_csv = APP_DIR / "data" / "energy_usage.csv"
if not default_csv.exists():
    default_csv = APP_DIR / "energy_usage.csv"

try:
    if uploaded_file is not None:
        data = read_and_validate_csv(uploaded_file)
        st.success(f"Loaded {len(data):,} usage rows from your CSV.")
    elif default_csv.exists():
        data = read_and_validate_csv(default_csv)
        st.info("Showing the included sample dataset. Upload a CSV to analyze your data.")
    else:
        st.error("No CSV uploaded and the bundled sample CSV could not be found.")
        st.stop()
except ValueError as exc:
    st.error(str(exc))
    st.stop()

with st.expander("CSV preview", expanded=False):
    st.dataframe(data.head(20), use_container_width=True, hide_index=True)

households = sorted(data["house_id"].unique().tolist())
selected_house = st.selectbox("Household", households)
house_data = data[data["house_id"] == selected_house].copy()
min_date = house_data["date"].min().date()
max_date = house_data["date"].max().date()
selected_dates = st.date_input(
    "Analysis period",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)
if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
    start_date, end_date = selected_dates
else:
    start_date = end_date = selected_dates
if start_date is None or end_date is None:
    st.info("Select both a start date and an end date to view the analysis.")
    st.stop()

period_data = house_data[
    house_data["date"].dt.date.between(start_date, end_date)
].copy()
if period_data.empty:
    st.warning("No usage rows are available for this household and period.")
    st.stop()

daily = daily_summary(period_data)
weekly = (
    daily.set_index("date")["daily_kwh"]
    .resample("W-MON")
    .sum()
    .rename("weekly_kwh")
    .reset_index()
)
monthly = (
    daily.set_index("date")["daily_kwh"]
    .resample("MS")
    .sum()
    .rename("monthly_kwh")
    .reset_index()
)
total_kwh = float(period_data["kwh_used"].sum())
base_bill = calculate_bill(total_kwh)
peak_days = daily.nlargest(min(3, len(daily)), "daily_kwh")

metric_columns = st.columns(4)
metric_columns[0].metric("Period usage", f"{total_kwh:,.1f} kWh")
metric_columns[1].metric("Average per day", f"{daily['daily_kwh'].mean():,.1f} kWh")
metric_columns[2].metric("Peak day", f"{peak_days.iloc[0]['daily_kwh']:,.1f} kWh")
metric_columns[3].metric("Estimated bill", f"₹{base_bill:,.2f}")
st.caption(
    "Estimate uses an illustrative progressive slab tariff for the selected period; "
    "it is not a utility invoice."
)

st.subheader("Usage trend")
chart = go.Figure()
chart.add_trace(
    go.Scatter(
        x=daily["date"],
        y=daily["daily_kwh"],
        mode="lines+markers",
        name="Daily usage",
        line={"color": "#2d8063", "width": 3},
    )
)
chart.add_trace(
    go.Scatter(
        x=peak_days["date"],
        y=peak_days["daily_kwh"],
        mode="markers",
        name="Peak days",
        marker={"color": "#e07842", "size": 12, "symbol": "diamond"},
    )
)
chart.update_layout(
    xaxis_title="Date",
    yaxis_title="Electricity use (kWh)",
    hovermode="x unified",
    margin={"l": 10, "r": 10, "t": 20, "b": 10},
    legend={"orientation": "h", "y": 1.12},
)
st.plotly_chart(chart, use_container_width=True)

st.subheader("Daily, weekly and monthly usage")
usage_tabs = st.tabs(["Daily", "Weekly", "Monthly"])
with usage_tabs[0]:
    st.dataframe(daily, use_container_width=True, hide_index=True)
with usage_tabs[1]:
    st.dataframe(weekly, use_container_width=True, hide_index=True)
with usage_tabs[2]:
    st.dataframe(monthly, use_container_width=True, hide_index=True)

st.subheader("AI usage patterns and saving ideas")
st.caption(f"Insights generated with Groq API model `{MODEL_NAME}`.")
api_key = load_api_key()
prompt_path = APP_DIR / "prompts" / "energy_insights.txt"
if not api_key:
    st.info(
        "Add GROQ_API_KEY to Streamlit secrets or a local .env file to generate "
        "AI-powered explanations and saving tips. Bill and usage summaries are available now."
    )
elif not prompt_path.exists():
    st.error("The AI prompt file is missing: prompts/energy_insights.txt")
else:
    if st.button("Generate AI insights", type="primary"):
        st.session_state.pop("energy_insights", None)
        st.session_state.pop("energy_insights_house", None)
        st.session_state.pop("energy_insights_period", None)
        try:
            prompt_template = prompt_path.read_text(encoding="utf-8")
            insights = request_insights(
                build_insight_payload(period_data, daily),
                api_key,
                prompt_template,
            )
            st.session_state["energy_insights"] = insights
            st.session_state["energy_insights_house"] = selected_house
            st.session_state["energy_insights_period"] = (
                start_date.isoformat(),
                end_date.isoformat(),
            )
        except requests.Timeout:
            st.error("The Groq API request timed out. Please try again.")
        except requests.RequestException as exc:
            st.error(f"Could not reach the Groq API: {exc}")
        except (KeyError, IndexError, TypeError, json.JSONDecodeError, ValueError) as exc:
            st.error(f"The AI response could not be used: {exc}")

    saved_insights = st.session_state.get("energy_insights")
    same_selection = (
        st.session_state.get("energy_insights_house") == selected_house
        and st.session_state.get("energy_insights_period")
        == (start_date.isoformat(), end_date.isoformat())
    )
    if saved_insights and same_selection:
        st.write(saved_insights["pattern_explanation"])
        st.markdown("**Five specific saving tips**")
        for index, tip in enumerate(saved_insights["tips"], start=1):
            st.markdown(
                f"**{index}. {tip['title']}** — {tip['action']}  \n"
                f"*Pattern link:* {tip['pattern_link']}  \n"
                f"*Possible usage reduction for the what-if:* "
                f"{tip['reduction_pct']:.1f}%"
            )

        st.markdown("**What-if bill comparison**")
        chosen_tip_index = st.selectbox(
            "Choose one tip to model",
            options=list(range(len(saved_insights["tips"]))),
            format_func=lambda index: (
                f"{index + 1}. {saved_insights['tips'][index]['title']}"
            ),
        )
        chosen_tip = saved_insights["tips"][chosen_tip_index]
        what_if_kwh = total_kwh * (1 - chosen_tip["reduction_pct"] / 100)
        what_if_bill = calculate_bill(what_if_kwh)
        saved_amount = base_bill - what_if_bill
        comparison = st.columns(3)
        comparison[0].metric("Current estimate", f"₹{base_bill:,.2f}")
        comparison[1].metric("What-if estimate", f"₹{what_if_bill:,.2f}")
        comparison[2].metric(
            "Estimated difference",
            f"₹{saved_amount:,.2f}",
            delta=f"{chosen_tip['reduction_pct']:.1f}% usage scenario",
            delta_color="normal",
        )
        st.caption(
            "The what-if applies the selected tip's AI-proposed usage reduction to "
            "the period total, then recalculates both bills with the same pandas "
            "slab calculator. It is an assumption, not a guaranteed saving."
        )
