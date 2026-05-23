import matplotlib.pyplot as plt
import seaborn as sns
import folium


def save_flood_count_chart(df):
    plt.figure(figsize=(12, 6))
    sns.countplot(x="Province", data=df)
    plt.title("Flood Frequency by Province")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("visuals/charts/flood_frequency.png")
    plt.close()


def save_rainfall_distribution(df):
    plt.figure(figsize=(10, 6))
    sns.histplot(df["Rainfall"], bins=30, kde=True)
    plt.title("Rainfall Distribution")
    plt.tight_layout()
    plt.savefig("visuals/charts/rainfall_distribution.png")
    plt.close()


def save_correlation_heatmap(df):
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("visuals/charts/correlation_heatmap.png")
    plt.close()


def create_map(df):
    pakistan_map = folium.Map(location=[30.3753, 69.3451], zoom_start=5)

    color_map = {
        "High": "red",
        "Medium": "orange",
        "Low": "green"
    }

    for _, row in df.iterrows():
        if "Latitude" in df.columns and "Longitude" in df.columns:
            folium.CircleMarker(
                location=[row["Latitude"], row["Longitude"]],
                radius=8,
                popup=f"{row['District']} - {row['Risk_Level']} Risk",
                color=color_map.get(row["Risk_Level"], "blue"),
                fill=True,
                fill_opacity=0.7
            ).add_to(pakistan_map)

    pakistan_map.save("visuals/flood_map.html")
    return pakistan_map