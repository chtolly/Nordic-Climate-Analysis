#this module performs individual analysis on weather data for Nordic cities
import pandas as pd
import matplotlib.pyplot as plt
#load dataframe
def load_df():
    return pd.read_csv("weather_2024.csv", parse_dates=["time"])
# plot monthly temperatures
def monthly_temperature_plot(finaldf):
    finaldf["month"] = finaldf["time"].dt.month
    cities = finaldf["city"].unique()

    for city in cities:
        citydf = finaldf[finaldf["city"] == city]
        monthly_avg = citydf.groupby("month")["avg_2m_temp"].mean()
        monthly_avg.plot(label=city)

    plt.legend()
    plt.title("Average Monthly Temperature City Wise")
    plt.xlabel("Month")
    plt.ylabel("Temperature (°C)")
    plt.show()
#plot temperature ranges
def temperature_range_plot(finaldf):
    temp_ranges = finaldf.groupby("city")["temp_range"].mean().sort_values(ascending=False)
    temp_ranges.plot(kind="bar", title="Average Daily Temperature Range City Wise")
    plt.xlabel("City")
    plt.ylabel("Temperature in Celsius")
    plt.show()
#plot precipitation sums
def precipitation_plot(finaldf):
    precip_sum_df = finaldf.groupby("city")["precipitation_sum"].sum()
    precip_sum_df.plot(kind="bar", title="Total Yearly Precipitation")
    plt.xlabel("City")
    plt.ylabel("Total precipitation in mm")
    plt.show()
#plot city with highest average temperature
def hottest_city(finaldf):
    yearly_avg = finaldf.groupby("city")["avg_2m_temp"].mean().sort_values(ascending=False)
    print(yearly_avg)
    print(f"City with highest average temperature: {yearly_avg.idxmax()} and average temperature: {yearly_avg.max()} °C")
#coldest week out of all cities
def coldest_week(finaldf):
    finaldf["week"] = finaldf["time"].dt.isocalendar().week
    weeklydf = finaldf.groupby(["city", "week"])["avg_2m_temp"].mean().reset_index()
    coldest = weeklydf.loc[weeklydf["avg_2m_temp"].idxmin()]
    print(f"Coldest week {coldest['week']} in {coldest['city']} with average temperature for that week: {coldest['avg_2m_temp']} °C")

def run_weather_analysis():
    df = load_df()
    monthly_temperature_plot(df)
    temperature_range_plot(df)
    precipitation_plot(df)
    hottest_city(df)
    coldest_week(df)

if __name__ == "__main__":
    run_weather_analysis()
