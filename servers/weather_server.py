"""
MCP Server: Open-Meteo Weather API
Provides weather forecast tools — no API key required.
"""

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("weather-server")

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WMO_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


async def _geocode(city: str) -> tuple[float, float, str, str]:
    """Resolve city name to (lat, lon, resolved_name, timezone)."""
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(
            GEOCODING_URL, params={"name": city, "count": 1, "language": "en"}
        )
        resp.raise_for_status()
        data = resp.json()

    if not data.get("results"):
        raise ValueError(f"City not found: '{city}'")

    r = data["results"][0]
    return (
        r["latitude"],
        r["longitude"],
        f"{r['name']}, {r.get('country', '')}",
        r.get("timezone", "UTC"),
    )


@mcp.tool()
async def get_current_weather(city: str) -> dict:
    """
    Get the current weather conditions for a given city.

    Args:
        city: City name (e.g. 'London', 'New York', 'Tokyo')

    Returns:
        Dictionary with temperature, humidity, wind speed, weather condition, etc.
    """
    lat, lon, resolved_name, timezone = await _geocode(city)

    params = {
        "latitude": lat,
        "longitude": lon,
        "current": [
            "temperature_2m",
            "relative_humidity_2m",
            "apparent_temperature",
            "weather_code",
            "wind_speed_10m",
            "wind_direction_10m",
            "precipitation",
            "cloud_cover",
            "pressure_msl",
            "is_day",
        ],
        "wind_speed_unit": "kmh",
        "timezone": timezone,
    }

    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(FORECAST_URL, params=params)
        resp.raise_for_status()
        data = resp.json()

    current = data["current"]
    wmo = current.get("weather_code", 0)
    condition = WMO_CODES.get(wmo, f"Unknown (WMO {wmo})")

    return {
        "city": resolved_name,
        "time": current["time"],
        "temperature_c": current["temperature_2m"],
        "feels_like_c": current["apparent_temperature"],
        "humidity_pct": current["relative_humidity_2m"],
        "wind_speed_kmh": current["wind_speed_10m"],
        "wind_direction_deg": current["wind_direction_10m"],
        "precipitation_mm": current["precipitation"],
        "cloud_cover_pct": current["cloud_cover"],
        "pressure_hpa": current["pressure_msl"],
        "condition": condition,
        "is_day": bool(current["is_day"]),
    }


@mcp.tool()
async def get_weather_forecast(city: str, days: int = 7) -> dict:
    """
    Get a daily weather forecast for up to 16 days for a given city.

    Args:
        city: City name (e.g. 'Paris', 'Berlin', 'Sydney')
        days: Number of forecast days (1–16, default 7)

    Returns:
        Dictionary with daily min/max temperatures, conditions, precipitation, and UV index.
    """
    days = max(1, min(days, 16))
    lat, lon, resolved_name, timezone = await _geocode(city)

    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": [
            "weather_code",
            "temperature_2m_max",
            "temperature_2m_min",
            "apparent_temperature_max",
            "apparent_temperature_min",
            "precipitation_sum",
            "precipitation_probability_max",
            "wind_speed_10m_max",
            "uv_index_max",
            "sunrise",
            "sunset",
        ],
        "forecast_days": days,
        "wind_speed_unit": "kmh",
        "timezone": timezone,
    }

    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(FORECAST_URL, params=params)
        resp.raise_for_status()
        data = resp.json()

    daily = data["daily"]
    forecast_days = []
    for i, date in enumerate(daily["time"]):
        wmo = daily["weather_code"][i]
        forecast_days.append(
            {
                "date": date,
                "condition": WMO_CODES.get(wmo, f"Unknown (WMO {wmo})"),
                "temp_max_c": daily["temperature_2m_max"][i],
                "temp_min_c": daily["temperature_2m_min"][i],
                "feels_like_max_c": daily["apparent_temperature_max"][i],
                "feels_like_min_c": daily["apparent_temperature_min"][i],
                "precipitation_mm": daily["precipitation_sum"][i],
                "precipitation_probability_pct": daily["precipitation_probability_max"][
                    i
                ],
                "wind_speed_max_kmh": daily["wind_speed_10m_max"][i],
                "uv_index_max": daily["uv_index_max"][i],
                "sunrise": daily["sunrise"][i],
                "sunset": daily["sunset"][i],
            }
        )

    return {
        "city": resolved_name,
        "forecast_days": forecast_days,
    }


@mcp.tool()
async def get_hourly_weather(city: str, hours: int = 24) -> dict:
    """
    Get hourly weather data for a given city.

    Args:
        city: City name
        hours: Number of hours to return (1–48, default 24)

    Returns:
        Dictionary with hourly temperature, precipitation probability, wind speed, etc.
    """
    hours = max(1, min(hours, 48))
    lat, lon, resolved_name, timezone = await _geocode(city)

    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "apparent_temperature",
            "precipitation_probability",
            "weather_code",
            "wind_speed_10m",
            "cloud_cover",
            "visibility",
        ],
        "forecast_hours": hours,
        "wind_speed_unit": "kmh",
        "timezone": timezone,
    }

    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.get(FORECAST_URL, params=params)
        resp.raise_for_status()
        data = resp.json()

    hourly = data["hourly"]
    result_hours = []
    for i, ts in enumerate(hourly["time"]):
        wmo = hourly["weather_code"][i]
        result_hours.append(
            {
                "time": ts,
                "temperature_c": hourly["temperature_2m"][i],
                "feels_like_c": hourly["apparent_temperature"][i],
                "humidity_pct": hourly["relative_humidity_2m"][i],
                "precipitation_probability_pct": hourly["precipitation_probability"][i],
                "wind_speed_kmh": hourly["wind_speed_10m"][i],
                "cloud_cover_pct": hourly["cloud_cover"][i],
                "visibility_m": hourly["visibility"][i],
                "condition": WMO_CODES.get(wmo, f"Unknown (WMO {wmo})"),
            }
        )

    return {
        "city": resolved_name,
        "hourly_forecast": result_hours,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
