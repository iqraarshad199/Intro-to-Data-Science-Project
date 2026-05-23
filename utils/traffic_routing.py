import requests

# Your ORS API key
ORS_API_KEY = "eyJvcmciOiI1YjNjZTM1OTc4NTExMTAwMDFjZjYyNDgiLCJpZCI6ImIyMzYwNDI4OTIxYTQxOWE4MjNlY2I4OWY4ZmY2NjMyIiwiaCI6Im11cm11cjY0In0="

def snap_to_road(lat, lon):
    """
    Snaps a given coordinate to the nearest routable road using ORS geocoding.
    Returns snapped coordinates (lat, lon). If fails, returns original.
    """
    url = "https://api.openrouteservice.org/geocode/reverse"
    params = {
        "api_key": ORS_API_KEY,
        "point.lat": lat,
        "point.lon": lon,
        "size": 1
    }
    try:
        resp = requests.get(url, params=params, timeout=10)
        data = resp.json()
        features = data.get("features", [])
        if features:
            coords = features[0]["geometry"]["coordinates"]
            return coords[1], coords[0]  # lat, lon
        return lat, lon
    except Exception as e:
        print("Snap to road failed:", e)
        return lat, lon

def get_live_route(start_lat, start_lon, end_lat, end_lon):
    """
    Returns route coordinates and estimated travel time (minutes)
    using OpenRouteService Directions API.
    Falls back to straight-line if no route found.
    """
    # Snap start and end to nearest roads
    start_lat, start_lon = snap_to_road(start_lat, start_lon)
    end_lat, end_lon = snap_to_road(end_lat, end_lon)

    url = "https://api.openrouteservice.org/v2/directions/driving-car"
    headers = {"Authorization": ORS_API_KEY, "Content-Type": "application/json"}
    body = {"coordinates": [[start_lon, start_lat], [end_lon, end_lat]], "instructions": False}

    try:
        response = requests.post(url, json=body, headers=headers, timeout=10)
        data = response.json()
        if "features" in data and len(data["features"]) > 0:
            coords = data["features"][0]["geometry"]["coordinates"]
            route_points = [[c[1], c[0]] for c in coords]  # convert to [lat, lon]
            travel_time = data["features"][0]["properties"]["summary"]["duration"] / 60
            return route_points, travel_time
        else:
            # Fallback to straight line
            return [[start_lat, start_lon], [end_lat, end_lon]], 0
    except Exception as e:
        print(f"Error fetching ORS route: {e}")
        # fallback to straight line
        return [[start_lat, start_lon], [end_lat, end_lon]], 0