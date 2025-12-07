#this module fetches and processes historical weather data for Nordic cities
import requests
import pandas as pd

#city coordinates
cities = {
    "Oslo": (59.91, 10.75),
    "Stockholm": (59.33, 18.06),
    "Copenhagen": (55.68, 12.57),
    "Helsinki": (60.17, 24.94),
    "Reykjavik": (64.14, -21.94),
    "Roros": (62.5747, 11.3841)   # Røros
}

start_date = "2024-01-01"
end_date = "2024-12-31"
all_dfs = []

#fetch historical data for each city
for city, (lat, lon) in cities.items():
    print(f"Fetching data for {city}...")
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat}&longitude={lon}&"
        f"daily=temperature_2m_max,temperature_2m_min,precipitation_sum&"
        f"timezone=auto&start_date={start_date}&end_date={end_date}"
    )
    response = requests.get(url)
    data = response.json()
    df = pd.DataFrame(data["daily"])
    df["city"] = city
    all_dfs.append(df)

#combine all city dataframes
finaldf = pd.concat(all_dfs, ignore_index=True)
finaldf["time"] = pd.to_datetime(finaldf["time"])

finaldf["avg_2m_temp"] = (
    finaldf["temperature_2m_max"] + finaldf["temperature_2m_min"]
) / 2
finaldf["temp_range"] = (
    finaldf["temperature_2m_max"] - finaldf["temperature_2m_min"]
)

finaldf["month"] = finaldf["time"].dt.month
finaldf["week"] = finaldf["time"].dt.isocalendar().week

#save to csv
finaldf.to_csv("weather_2024.csv", index=False)
print("\nSaved processed dataset to weather_2024.csv")
