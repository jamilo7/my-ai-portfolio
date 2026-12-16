# WattWise — household energy insights

WattWise is a Streamlit app for exploring household electricity-use CSVs. Pandas
computes the usage summaries, peak days, illustrative slab bills, and what-if
bill comparisons. Optional plain-language explanations and saving tips come
from the Groq API.

## Problem and dataset source

The app helps households understand when electricity use is highest and explore
practical ways to reduce it. The included `data/energy_usage.csv` is a small
synthetic example dataset for demonstration; it is not utility-meter data and
does not identify a real household. Upload a CSV with these required columns:

`date, house_id, kwh_used, ac_hours, occupants, avg_temp_c`

## Run locally

1. Install Python 3.10 or later.
2. Install dependencies: `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and set `GROQ_API_KEY` to a Groq API key.
   Never commit `.env` or paste a key into source code.
4. Start the app with `streamlit run app.py`.

The sample data and pandas-based bill/usage displays work without an API key;
AI insights require a key.

## AI workflow and prompts

The app sends a compact JSON payload of pandas-computed period totals, daily
averages, correlations, and up to five hottest and highest-usage days. It does
not send the full CSV. The prompt in `prompts/energy_insights.txt` requests one
JSON response with a pattern explanation and five tips. The app validates that
response before displaying it. The selected tip's estimated reduction percentage
is used only as a what-if usage assumption; both bill estimates are recalculated
with the same pandas slab calculator.

**Model:** `openai/gpt-oss-120b` through the Groq Chat Completions API.

## Tariff and calculations

The code uses an illustrative progressive tariff: first 100 kWh at ₹3/kWh,
next 200 kWh at ₹5/kWh, next 300 kWh at ₹7/kWh, and additional usage at
₹8.50/kWh. These are example rates, not a claim about any utility's current
tariff. The estimate applies to the selected household and selected date range;
it is not a utility invoice.

## Testing and improvement

**Test results:** Not run. The app was not launched and tests were not run as
requested.

Before deployment, manually verify:

- The bundled sample CSV loads and the preview, daily/weekly/monthly summaries,
  peak-day chart markers, and bill card render.
- Empty, malformed, and missing-column CSVs show clear errors.
- With a valid Groq key, valid JSON displays five tips and the what-if comparison.
- Missing keys, API errors, and invalid AI JSON produce clear messages.
- Re-test the above after changes to CSV validation, prompts, or tariff logic.

## Responsible AI checks

- Pandas, not the LLM, computes all counts, totals, averages, correlations,
  filters, and bill estimates.
- Only the summarized rows and columns needed for insights are sent to Groq.
- AI tips are presented as suggestions with hypothetical, non-guaranteed
  reduction assumptions. The prompt discourages unsupported causal claims and
  unsafe advice.
- API failures and invalid output are surfaced; an AI response is not required
  for the core bill and usage views.

## Deployment and submission

Deploy this repository through [Streamlit Community Cloud](https://share.streamlit.io/).
Add `GROQ_API_KEY` under the deployed app's **Settings → Secrets**; do not add
the key to the repository. Confirm that the deployed app loads the included
sample CSV end-to-end.

- **Repository:** Add the GitHub repository URL after publishing this project.
- **Live app:** Add the Streamlit Community Cloud URL after deployment.

The repository and live app have not been published by this local project setup.
