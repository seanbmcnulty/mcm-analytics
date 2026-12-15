# Deribit relay (Render)

Small Python service (`app.py`, stdlib + `requests`) that forwards allowlisted GETs to Deribit's public API
for the Streamlit app, because Cloudflare answers 403 to Streamlit Community Cloud's servers.
Deployed on Render (free web service `mcm-deribit-relay`, root directory `relay`, build `pip install -r requirements.txt`,
start `python app.py`, env var `RELAY_TOKEN`). The app (lib/deribit.py) reads `DERIBIT_RELAY_URL` and `DERIBIT_RELAY_TOKEN`
from st.secrets or the environment. See `app.py` for the routes.
