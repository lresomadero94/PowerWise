# PowerWise — Capstone 1 prototype
Lawrence C. Resomadero | BSIS | Agusan del Sur State University

## Deploy
1. Extract ZIP. Upload all files (including .streamlit/config.toml if possible) to the root of a GitHub repository named powerwise. Do not upload just the ZIP.
2. Visit https://share.streamlit.io/ and sign in with GitHub.
3. Create app from existing repository, select main branch and app.py. Choose Python 3.11 or 3.12 if offered. Deploy.
4. Use the URL assigned by Streamlit. Suggested subdomain: powerwise-rosario (availability not verified).

Local run: `python -m pip install -r requirements.txt` then `python -m streamlit run app.py`.

Bundled files are synthetic. See README.txt for provenance, schema and limitations. Never publish identifiable household data. Model evaluation is chronological; regression uses previous month observed consumption for one-step-ahead prediction. Forecasting uses damped-trend exponential smoothing and compares a last-value baseline. Bill estimates exclude fixed charges and taxes. No real-world accuracy claimed.
