"""Single source of truth for the 15 features of model v1.1.0."""
NUMERIC = {  # name: (min, max) accepted by the API
    "Overall Qual": (1, 10), "Overall Cond": (1, 10), "Year Built": (1800, 2026),
    "Gr Liv Area": (1, 20000), "Lot Area": (1, 500000), "Total Bsmt SF": (0, 10000),
    "Garage Cars": (0, 10), "Garage Area": (0, 5000), "Full Bath": (0, 20),
    "Bedroom AbvGr": (0, 20),
}
CATEGORICAL = ["Neighborhood", "MS Zoning", "Bldg Type", "House Style", "Kitchen Qual"]
FEATURES = CATEGORICAL + list(NUMERIC)
MODEL_VERSION = "1.1.0"
REGISTERED_NAME = "ames-house-price"
