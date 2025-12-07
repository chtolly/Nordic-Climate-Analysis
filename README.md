This repository contains the code files for the project Machine Learning for Temperature Prediction in Data-Sparse Areas. All results and figures in the final report are generated using the four Python codes included here.

Files in This Repository
fetch_data.py            # Downloads 2024 daily weather data from Open-Meteo
individual_analysis.py   # Produces descriptive plots for individual cities
correlation_analysis.py  # Computes the correlations
roros.py                 # Main machine learning model predicting Røros temperature
weather_2024.csv         # Dataset created by fetch_data.py

How to Reproduce the Analysis

Fetch and prepare data

python fetch_data.py


Run descriptive analyses

python individual_analysis.py
python correlation_analysis.py


Run the Røros prediction model

python roros.py

Data Sources

Open-Meteo Archive API

Open-Meteo Forecast API (for real-time Røros comparison)

yr.no (MET Norway) for validation