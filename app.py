
import json
from pathlib import Path

import requests
import streamlit as st

META = json.loads(
    (Path(__file__).resolve().parent / "models/versions/v1.1.0/metadata.json")
    .read_text(encoding="utf-8")
)
NEIGHBORHOODS = META["categories"]["Neighborhood"]

st.set_page_config(
    page_title="Ames Home Price Estimator",
    
    layout="wide"
)

API_URL = st.sidebar.text_input(
    "FastAPI base URL",
    "http://127.0.0.1:8000"
).rstrip("/")

st.title(" Real Estate Price Prediction")
st.caption(
    "Ames, Iowa · Historical Housing Data · "
    "Machine Learning Estimation System"
)

st.warning(
    "This system provides an estimated property price based on "
    "historical Ames Housing data. It is not a formal appraisal "
    "or a current market price. The model uses the 15 "
    "fields below."
)

# API Connection
with st.sidebar:
    st.subheader("API Status")

    if st.button("Check API Connection"):
        try:
            response = requests.get(
                f"{API_URL}/health",
                timeout=5
            )
            response.raise_for_status()

            health = response.json()

            if health.get("model_loaded"):
                st.success(
                    f"API Connected - Model v{health.get('model_version')}"
                )
            else:
                st.warning("API Connected, but Model Not Loaded")

        except requests.RequestException as exc:
            st.error(f"Connection Failed: {exc}")

    if st.button("Show Monitoring Summary"):
        try:
            response = requests.get(f"{API_URL}/monitoring/summary", timeout=5)
            response.raise_for_status()
            st.json(response.json())
        except requests.RequestException as exc:
            st.error(f"Monitoring unavailable: {exc}")

st.divider()
st.subheader(" Property Characteristics")

with st.form("property_form"):

    left, right = st.columns(2)

    with left:
        st.markdown("#### Location & Property Type")

        neighborhood = st.selectbox(
            "Neighborhood",
            NEIGHBORHOODS,
            index=NEIGHBORHOODS.index("NAmes")
        )

        zoning = st.selectbox(
            "Zoning",
            ["RL", "RM", "FV", "RH", "C (all)"]
        )

        building_type = st.selectbox(
            "Building Type",
            ["1Fam", "2fmCon", "Duplex", "Twnhs", "TwnhsE"],
            help="Select the property building type."
        )

        house_style = st.selectbox(
            "House Style",
            [
                "1Story", "2Story", "1.5Fin",
                "SLvl", "SFoyer", "1.5Unf",
                "2.5Unf", "2.5Fin"
            ]
        )

        overall_qual = st.slider(
            "Overall Quality (1-10)", 1, 10, 6
        )

        overall_cond = st.slider(
            "Overall Condition (1-10)", 1, 10, 5
        )

        year_built = st.number_input(
            "Year Built",
            min_value=1800,
            max_value=2026,
            value=2000
        )

        living_area = st.number_input(
            "Living Area (sq ft)",
            min_value=200,
            max_value=10000,
            value=1600,
            step=50
        )

        lot_area = st.number_input(
            "Lot Area (sq ft)",
            min_value=500,
            max_value=100000,
            value=9000,
            step=250
        )

    with right:
        st.markdown("#### Interior & Facilities")

        basement_area = st.number_input(
            "Basement Area (sq ft)",
            min_value=0,
            max_value=5000,
            value=900,
            step=50
        )

        garage_cars = st.number_input(
            "Garage Capacity (Cars)",
            min_value=0,
            max_value=5,
            value=2
        )

        garage_area = st.number_input(
            "Garage Area (sq ft)",
            min_value=0,
            max_value=2000,
            value=450,
            step=25
        )

        full_bath = st.number_input(
            "Full Bathrooms",
            min_value=0,
            max_value=6,
            value=2
        )

        bedrooms = st.number_input(
            "Bedrooms",
            min_value=0,
            max_value=10,
            value=3
        )

        kitchen_quality = st.selectbox(
            "Kitchen Quality",
            ["TA", "Gd", "Ex", "Fa", "Po"]
        )

    submitted = st.form_submit_button(
        " Estimate Property Price",
        type="primary",
        use_container_width=True
    )

# Prediction
if submitted:

    features = {
        "Neighborhood": neighborhood,
        "MS Zoning": zoning,
        "Bldg Type": building_type,
        "House Style": house_style,
        "Overall Qual": overall_qual,
        "Overall Cond": overall_cond,
        "Year Built": year_built,
        "Gr Liv Area": living_area,
        "Lot Area": lot_area,
        "Total Bsmt SF": basement_area,
        "Garage Cars": garage_cars,
        "Garage Area": garage_area,
        "Full Bath": full_bath,
        "Bedroom AbvGr": bedrooms,
        "Kitchen Qual": kitchen_quality
    }

    try:
        with st.spinner("Predicting property price..."):

            response = requests.post(
                f"{API_URL}/predict",
                json={"features": features},
                timeout=30
            )

        if response.status_code == 422:
            st.error(
                f"Invalid input: {response.json().get('detail')}"
            )

        else:
            response.raise_for_status()
            result = response.json()

            st.success("Prediction Completed Successfully!")

            st.metric(
                label="Estimated Property Price",
                value=f"${result['predicted_sale_price_usd']:,.2f}"
            )

            st.caption("Currency: USD")

            st.info(result["note"])

            st.caption(f"Model version: {result['model_version']}")
            for message in result["warnings"]:
                st.warning(message)

    except requests.ConnectionError:
        st.error(
            "Cannot connect to FastAPI. "
            "Please start the API first."
        )

    except requests.Timeout:
        st.error("Request timed out. Please try again.")

    except requests.HTTPError as exc:
        st.error(f"API Error: {exc}")

    except requests.RequestException as exc:
        st.error(f"Request Failed: {exc}")

st.divider()

st.caption(
    f"Model: Gradient Boosting v{META['model_version']} | "
    "2,930 Historical Records | "
    "Area: Square Feet | Currency: USD"
)
