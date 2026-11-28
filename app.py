from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download


@st.cache_resource(show_spinner="Downloading model, first load takes a minute...")
def get_model_path():
    return Path(hf_hub_download(repo_id="JKpediredla/true-value-model", filename="model_p.pkl"))


MODEL_PATH = get_model_path()

st.set_page_config(page_title="TrueValue | Car Price Predictor", page_icon="🚗", layout="wide")

# ---------- Styling ----------
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1100px;}
    .hero {
        background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        padding: 2.2rem 2.5rem; border-radius: 18px; color: white; margin-bottom: 1.5rem;
    }
    .hero h1 {margin: 0; font-size: 2.3rem; color: white;}
    .hero p {margin: .4rem 0 0 0; color: #cfe3ee; font-size: 1.05rem;}
    .result-card {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        border-radius: 18px; padding: 1.8rem; text-align: center; color: white;
        box-shadow: 0 8px 24px rgba(17,153,142,.25);
    }
    .result-card .label {font-size: .95rem; opacity: .9; letter-spacing: .08em; text-transform: uppercase;}
    .result-card .price {font-size: 3rem; font-weight: 800; margin: .2rem 0;}
    .result-card .range {font-size: 1rem; opacity: .95;}
    .placeholder-card {
        border: 2px dashed #c9d3da; border-radius: 18px; padding: 3rem 1.5rem;
        text-align: center; color: #7b8a95;
    }
    .chip {
        display: inline-block; background: #eef3f6; color: #2c5364; border-radius: 999px;
        padding: .25rem .8rem; margin: .15rem .2rem; font-size: .85rem; font-weight: 600;
    }
    div.stButton > button {
        border-radius: 12px; height: 3rem; font-weight: 700; font-size: 1.05rem;
        background: linear-gradient(135deg, #2c5364, #203a43); color: white; border: none;
    }
    div.stButton > button:hover {filter: brightness(1.15); color: white;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Model loading ----------
@st.cache_resource(show_spinner="Loading model (~245 MB), please wait...")
def load_model():
    import sklearn.compose._column_transformer as ct
    if not hasattr(ct, "_RemainderColsList"):
        class _RemainderColsList(list):
            pass
        ct._RemainderColsList = _RemainderColsList

    model = joblib.load(MODEL_PATH)

    for _, tr, _cols in model.steps[0][1].transformers_:
        if hasattr(tr, "named_steps"):
            for step in tr.named_steps.values():
                if type(step).__name__ == "SimpleImputer" and not hasattr(step, "_fill_dtype"):
                    step._fill_dtype = getattr(step, "_fit_dtype", None)
    return model


@st.cache_data
def get_options(_model):
    pre = _model.steps[0][1]
    cat_pipe = pre.named_transformers_["categorical"]
    enc = next(s for s in cat_pipe.named_steps.values() if type(s).__name__ == "OneHotEncoder")
    cols = ["City", "State", "Make", "Model"]
    return {c: [str(v) for v in cats] for c, cats in zip(cols, enc.categories_)}


def predict_with_range(model, row):
    pre = model.steps[0][1]
    forest = model.steps[-1][1]
    X = pre.transform(row)
    tree_preds = np.array([t.predict(X)[0] for t in forest.estimators_])
    return (
        float(tree_preds.mean()),
        float(np.percentile(tree_preds, 10)),
        float(np.percentile(tree_preds, 90)),
    )


model = load_model()
opts = get_options(model)

if "history" not in st.session_state:
    st.session_state.history = []

# ---------- Header ----------
st.markdown(
    """
    <div class="hero">
        <h1>🚗 TrueValue Car Price Predictor</h1>
        <p>Enter your car's details and get an instant market price estimate.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1.1, 1], gap="large")

# ---------- Input form ----------
with left:
    st.subheader("Car details")
    c1, c2 = st.columns(2)
    with c1:
        make = st.selectbox("Make", opts["Make"], index=opts["Make"].index("Audi") if "Audi" in opts["Make"] else 0)
        year = st.slider("Year", 1995, 2026, 2018)
        state = st.selectbox("State", opts["State"], format_func=str.strip)
    with c2:
        model_name = st.selectbox("Model", opts["Model"])
        mileage = st.number_input("Mileage (miles)", min_value=0, max_value=500000, value=40000, step=1000)
        city = st.selectbox("City", opts["City"])

    predict_clicked = st.button("Predict price", use_container_width=True)

# ---------- Result ----------
with right:
    st.subheader("Estimate")
    if predict_clicked:
        row = pd.DataFrame([{
            "Year": year, "Mileage": mileage,
            "City": city, "State": state, "Make": make, "Model": model_name,
        }])
        price, low, high = predict_with_range(model, row)

        st.markdown(
            f"""
            <div class="result-card">
                <div class="label">Estimated price</div>
                <div class="price">${price:,.0f}</div>
                <div class="range">Likely range: ${low:,.0f} – ${high:,.0f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div style="margin-top:1rem">
                <span class="chip">{make}</span>
                <span class="chip">{model_name}</span>
                <span class="chip">{year}</span>
                <span class="chip">{mileage:,} mi</span>
                <span class="chip">{city.title()}, {state.strip().upper()}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.session_state.history.insert(0, {
            "Make": make, "Model": model_name, "Year": year, "Mileage": mileage,
            "City": city, "State": state.strip(), "Estimated Price ($)": round(price),
        })
    else:
        st.markdown(
            '<div class="placeholder-card">Fill in the details and press <b>Predict price</b> '
            "to see your estimate here.</div>",
            unsafe_allow_html=True,
        )

# ---------- History ----------
if st.session_state.history:
    st.markdown("---")
    h1, h2 = st.columns([4, 1])
    h1.subheader("Recent predictions")
    if h2.button("Clear history"):
        st.session_state.history = []
        st.rerun()
    st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)

st.caption("Estimates come from a Random Forest model and are for guidance only.")