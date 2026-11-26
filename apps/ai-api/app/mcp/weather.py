import logging
import os
import unicodedata
from typing import Any

import httpx
from mcp.server import MCPServer

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DEFAULT_LOCATION = "Krakow, Lesser Poland"

server = MCPServer("weather")


def _normalized_name(name: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFKD", name.casefold())
        if not unicodedata.combining(char)
    )


async def _json_request(
    client: httpx.AsyncClient, url: str, params: dict[str, Any]
) -> dict[str, Any]:
    try:
        response = await client.get(url, params=params)
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise RuntimeError("Open-Meteo is unavailable or returned invalid data.") from exc
    if not isinstance(data, dict):
        raise TypeError("Open-Meteo returned an invalid response.")
    return data


async def _fetch_weather(location: str, client: httpx.AsyncClient) -> dict[str, Any]:
    geocoding = await _json_request(
        client,
        GEOCODING_URL,
        {"name": location, "count": 5, "language": "en", "format": "json"},
    )
    results = geocoding.get("results", [])
    if not isinstance(results, list):
        raise TypeError("Open-Meteo returned invalid location data.")
    if not results:
        return {"status": "not_found", "location": location}

    if any(not isinstance(item, dict) for item in results):
        raise RuntimeError("Open-Meteo returned invalid location data.")
    search_name = _normalized_name(location.split(",", 1)[0].strip())
    exact = [
        item
        for item in results
        if isinstance(item.get("name"), str) and _normalized_name(item["name"]) == search_name
    ]
    candidates = exact or results
    if len(candidates) > 1:
        return {
            "status": "ambiguous",
            "message": "Ask the user to specify a country or region before choosing a location.",
            "candidates": [
                {key: item.get(key) for key in ("name", "admin1", "country")} for item in candidates
            ],
        }

    place = candidates[0]
    latitude = place.get("latitude")
    longitude = place.get("longitude")
    if (
        not isinstance(place.get("name"), str)
        or isinstance(latitude, bool)
        or not isinstance(latitude, (int, float))
        or isinstance(longitude, bool)
        or not isinstance(longitude, (int, float))
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
    ):
        raise RuntimeError("Open-Meteo returned invalid location coordinates.")

    forecast = await _json_request(
        client,
        FORECAST_URL,
        {
            "latitude": latitude,
            "longitude": longitude,
            "timezone": "auto",
            "forecast_days": 7,
            "current": (
                "temperature_2m,apparent_temperature,relative_humidity_2m,"
                "precipitation,weather_code,wind_speed_10m"
            ),
            "daily": (
                "weather_code,temperature_2m_max,temperature_2m_min,"
                "precipitation_sum,precipitation_probability_max,wind_speed_10m_max"
            ),
        },
    )
    current = forecast.get("current")
    daily = forecast.get("daily")
    if (
        not isinstance(current, dict)
        or not isinstance(current.get("time"), str)
        or not isinstance(daily, dict)
        or not isinstance(daily.get("time"), list)
        or len(daily["time"]) != 7
        or not isinstance(forecast.get("current_units"), dict)
        or not isinstance(forecast.get("daily_units"), dict)
        or not isinstance(forecast.get("timezone"), str)
    ):
        raise RuntimeError("Open-Meteo returned incomplete weather data.")
    current_fields = (
        "temperature_2m",
        "apparent_temperature",
        "relative_humidity_2m",
        "precipitation",
        "weather_code",
        "wind_speed_10m",
    )
    daily_fields = (
        "weather_code",
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "precipitation_probability_max",
        "wind_speed_10m_max",
    )
    if any(field not in current for field in current_fields) or any(
        not isinstance(daily.get(field), list) or len(daily[field]) != 7 for field in daily_fields
    ):
        raise RuntimeError("Open-Meteo returned incomplete weather data.")
    return {
        "status": "ok",
        "source": "Open-Meteo",
        "location": {key: place.get(key) for key in ("name", "admin1", "country")},
        "timezone": forecast["timezone"],
        "current": current,
        "current_units": forecast["current_units"],
        "daily": daily,
        "daily_units": forecast["daily_units"],
    }


@server.tool()
async def get_weather(location: str = "") -> dict[str, Any]:
    """Get current weather and a seven-day forecast from Open-Meteo.

    Location is a city, optionally followed by a country or region, e.g. "Paris, France".
    Leave it empty for the configured default. If the result is ambiguous, ask the user to clarify.
    """
    location = (
        location.strip() or os.environ.get("WEATHER_DEFAULT_LOCATION", DEFAULT_LOCATION).strip()
    )
    if not 2 <= len(location) <= 120 or any(ord(char) < 32 for char in location):
        raise ValueError("Location must be 2 to 120 characters without control characters.")
    async with httpx.AsyncClient(timeout=10.0, follow_redirects=False) as client:
        return await _fetch_weather(location, client)


if __name__ == "__main__":
    logging.getLogger("httpx").setLevel(logging.WARNING)
    server.run(transport="stdio")
