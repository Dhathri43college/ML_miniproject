import os
from flask import Flask, render_template, request, jsonify
import cohere
import pandas as pd
from scipy.spatial import KDTree
import numpy as np
from sklearn.preprocessing import LabelEncoder
import requests
import json
import pickle
import xgboost as xgb

app = Flask(__name__)

# Initialize Cohere with your API key
cohere_api_key = "Zppye9OdNDcXgkNIhaAVlvbFNzBnDmX6A095XOJK"
# cohere_api_key = "bWAmXD1sME2U2Tf4Ulvcp4MpQVpWpDjFENy9e3VN"
co = cohere.Client(cohere_api_key)

with open('asteroid_compositions_from_ecocell.json') as f:
    compo = json.load(f)

csv_file = "updated_dataset_main.csv"  # Replace with the path to your dataset
# Load your dataset for KDTree search
df = pd.read_csv(csv_file)

global predicted_class_label
global asteroid_details


# Helper function to format responses for better readability
def format_response(response):
    sections = response.split("\n")
    formatted = ""
    for section in sections:
        if ":" in section:
            formatted += f"<b>{section.split(':')[0]}:</b> {section.split(':')[1]}<br>"
        else:
            formatted += f"{section}<br>"
    return formatted.strip()


# Function to search for a nested key in JSON
def find_nested_key(json_obj, search_key):
    if isinstance(json_obj, dict):
        for key, value in json_obj.items():
            if key == search_key:
                return value
            elif isinstance(value, (dict, list)):
                result = find_nested_key(value, search_key)
                if result is not None:
                    return result
    elif isinstance(json_obj, list):
        for item in json_obj:
            result = find_nested_key(item, search_key)
            if result is not None:
                return result
    return None


# Function to find the absolute magnitude from the 'phys_par' section of the API response
def get_absolute_magnitude(data, keys, values):
    if keys in data:
        for item in data[keys]:
            if 'title' in item and item['title'].lower() == values:
                return item.get('value', 'N/A')
    return 'N/A'


# Function to extract and save orbital elements into a dictionary
def extract_orbital_elements(data):
    elements = data.get('orbit', {}).get('elements', [])
    extracted_elements = {}
    for element in elements:
        label = element.get("title")
        value = element.get("value")
        if label and value:
            extracted_elements[label] = value
    return extracted_elements


# Helper function to generate responses from the Cohere model
def generate_response(prompt, max_tokens):
    try:
        response = co.generate(
            model="command-r-plus",
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=0.7,
        )
        return response.generations[0].text.strip()
    except Exception as e:
        print("Error:", e)
        return "Unable to generate a response at this time."


@app.route("/")
def index():
    return render_template("index.html")


@app.route('/get-composition', methods=['POST'])
def get_composition():
    global predicted_class_label
    spk_id = request.json.get('spk_id')
    print(spk_id in compo)

    if spk_id in compo:
        composition = compo[spk_id]
        print(f"Composition for SPK ID {spk_id}:")
        print(composition)
        return jsonify({"status": "success", "data": composition})
    else:
        if predicted_class_label == 'S-type':
            composition = compo["20000433"]
            print(f"Composition for SPK ID {spk_id}:")
            print(composition)
            return jsonify({"status": "success", "data": composition})
        elif predicted_class_label == 'C-type':
            composition = compo["20000002"]
            print(f"Composition for SPK ID {spk_id}:")
            print(composition)
            return jsonify({"status": "success", "data": composition})
        elif predicted_class_label == 'X-type':
            composition = compo["20005751"]
            print(f"Composition for SPK ID {spk_id}:")
            print(composition)
            return jsonify({"status": "success", "data": composition})


def get_fixed_mining_instructions(asteroid_type):
    instructions = {
        "C-type": [
            "1. Analyse the asteroid's orbit and determine a suitable mission trajectory.",
            "2. Conduct remote sensing to identify carbonaceous materials and possible water-bearing minerals.",
            "3. Deploy robotic spacecraft equipped with cameras and spectrometers.",
            "4. Use low-impact excavation techniques to collect surface and subsurface samples.",
            "5. Extract and process water-bearing materials in a controlled environment.",
            "6. Store collected samples securely for scientific analysis and future resource utilization."
        ],
        "S-type": [
            "1. Calculate the safest spacecraft trajectory and rendezvous conditions.",
            "2. Survey the asteroid to identify silicate minerals and metal-rich regions.",
            "3. Deploy robotic exploration equipment to map the surface.",
            "4. Use robotic drilling and controlled excavation for sample collection.",
            "5. Separate useful minerals using suitable processing technologies.",
            "6. Store and transport extracted materials using secure containment systems."
        ],
        "X-type": [
            "1. Analyse the asteroid's orbital characteristics and mission accessibility.",
            "2. Perform remote sensing to identify potential metal-rich regions.",
            "3. Deploy robotic spacecraft for detailed surface mapping.",
            "4. Use controlled robotic excavation and sample collection.",
            "5. Evaluate metal composition through onboard spectroscopy and laboratory analysis.",
            "6. Process and store verified valuable materials using suitable containment systems."
        ]
    }

    return "<br>".join(instructions.get(
        asteroid_type,
        ["Asteroid classification unavailable. Further scientific analysis is required."]
    ))


def get_fixed_mining_recommendations(asteroid_type):
    recommendations = {
        "C-type": [
            "Recommended technology: Robotic drilling and sampling systems.",
            "Resource focus: Water-bearing minerals and carbonaceous compounds.",
            "Processing: Thermal extraction and water purification.",
            "Exploration: Spectrometers and remote sensing instruments.",
            "Priority: Identify volatile resources while minimizing material loss."
        ],
        "S-type": [
            "Recommended technology: Robotic excavation and mineral separation systems.",
            "Resource focus: Silicate minerals and metal-bearing materials.",
            "Processing: Crushing, sorting and material separation.",
            "Exploration: Imaging systems and mineral spectroscopy.",
            "Priority: Efficient sample collection and mineral characterization."
        ],
        "X-type": [
            "Recommended technology: Robotic excavation and precision sampling systems.",
            "Resource focus: Potential metal-rich deposits.",
            "Processing: Magnetic separation and material analysis where appropriate.",
            "Exploration: Spectroscopy and high-resolution surface mapping.",
            "Priority: Verify metal concentrations before considering extraction."
        ]
    }

    return "<br>".join(recommendations.get(
        asteroid_type,
        ["No specific recommendation available until asteroid composition is verified."]
    ))


@app.route("/analyze", methods=["POST"])
def analyze():
    global predicted_class_label
    global asteroid_details
    global mission_cost
    global benefits
    global spk_id

    model_path = 'xgboost_model_updated.pkl'  # Replace with the correct model filename
    with open(model_path, 'rb') as file:
        model = pickle.load(file)

    # Define label mapping
    label_mapping = {
        0: "C-type",  # Replace with actual type names
        1: "S-type",
        2: "X-type",
        # Add more mappings if needed
    }

    absolute_magnitude
