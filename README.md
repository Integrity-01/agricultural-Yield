# Agriculture Field Prediction System

This project predicts optimal crops, yield potential, and soil suitability using machine learning, with an interactive Streamlit UI.

## Features
- Crop recommendation based on soil and weather inputs
- Yield prediction
- Soil analysis via CSV upload
- Model selection (Random Forest, XGBoost, etc.)
- Visualization of results
- Export predictions (PDF/CSV)

## Tech Stack
- Python, scikit-learn, XGBoost, LightGBM
- Streamlit
- pandas, numpy, matplotlib
- Optional: OpenWeatherMap API

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run the app: `streamlit run app.py`

## Folder Structure
- `app.py` — Main Streamlit app
- `models/` — ML model scripts
- `data/` — Sample CSVs
- `utils/` — Helper functions

## Contributing
Pull requests welcome!
