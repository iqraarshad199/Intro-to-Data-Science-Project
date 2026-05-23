import requests

def get_live_weather(latitude, longitude):
    """Fetch current weather and rainfall from Open-Meteo API."""
    url = (
    f"https://api.open-meteo.com/v1/forecast"
    f"?latitude={latitude}&longitude={longitude}"
    "&current_weather=true&hourly=temperature_2m,precipitation"
    "&timezone=Asia/Karachi"
    )
    try:
        response = requests.get(url, timeout=10)
        data = response.json()

        # current weather dictionary
        current = data.get("current_weather", {})

        # hourly precipitation array
        hourly_precip = data.get("hourly", {}).get("precipitation", [0])

        return {
            "temperature": current.get("temperature", 0),
            "humidity": current.get("relativehumidity", 0),  # optional
            "rain": hourly_precip[0] if len(hourly_precip) > 0 else 0,
            "precipitation": hourly_precip[0] if len(hourly_precip) > 0 else 0
        }

    except Exception as e:
        print("Error fetching live weather:", e)
        return {"temperature": 0, "humidity": 0, "rain": 0, "precipitation": 0}