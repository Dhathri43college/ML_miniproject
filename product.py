import json
import logging
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xgboost as xgb
from flask import Flask, jsonify, render_template, request, session
from scipy.spatial import KDTree
from sklearn.preprocessing import LabelEncoder


# ---------------------------------------------------------------------------
# App configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "change-this-development-secret")

app.config["JSON_SORT_KEYS"] = False
logging.basicConfig(level=logging.INFO)

DATASET_PATH = BASE_DIR / "updated_dataset_main.csv"
COMPOSITION_PATH = BASE_DIR / "asteroid_compositions_from_ecocell.json"
MODEL_PATH = BASE_DIR / "xgboost_model_updated.pkl"

NASA_API_URL = "https://ssd-api.jpl.nasa.gov/sbdb.api"

# IMPORTANT:
# This mapping must match the class encoding used when the XGBoost model
# was trained. Change it if your training code used a different class order.
LABEL_MAPPING = {
    0: "C-type",
    1: "S-type",
    2: "X-type",
