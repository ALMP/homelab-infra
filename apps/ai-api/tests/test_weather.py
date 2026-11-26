import sys

import httpx
import pytest
from mcp import Client

from app.core.config import MCPStdioServer
from app.mcp import weather
from app.services import mcp as mcp_service

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def forecast():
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
    return {
        "timezone": "Europe/Warsaw",
        "current": {"time": "2026-11-26T12:00", **dict.fromkeys(current_fields, 10)},
        "current_units": {"temperature_2m": "°C"},
        "daily": {"time": ["2026-11-26"] * 7, **dict.fromkeys(daily_fields, [10] * 7)},
        "daily_units": {"temperature_2m_max": "°C"},
    }


def place(name="Krakow", admin1="Lesser Poland", country="Poland"):
    return {
        "name": name,
        "admin1": admin1,
        "country": country,
        "latitude": 50.06,
        "longitude": 19.94,
    }


async def test_weather_returns_current_conditions_and_seven_days():
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.host == "geocoding-api.open-meteo.com":
            return httpx.Response(200, json={"results": [place()]})
        return httpx.Response(200, json=forecast())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await weather._fetch_weather("Krakow, Lesser Poland", client)

    assert result["status"] == "ok"
    assert result["location"]["name"] == "Krakow"
    assert result["current"]["temperature_2m"] == 10
    assert len(result["daily"]["time"]) == 7
    assert requests[0].url.params["name"] == "Krakow, Lesser Poland"
    assert requests[1].url.params["forecast_days"] == "7"
    assert requests[1].url.params["timezone"] == "auto"


async def test_ambiguous_city_requires_clarification_without_forecast():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "results": [
                    place("Paris", "Ile-de-France", "France"),
                    place("Paris", "Texas", "United States"),
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await weather._fetch_weather("Paris", client)

    assert result["status"] == "ambiguous"
    assert {candidate["country"] for candidate in result["candidates"]} == {
        "France",
        "United States",
    }
    assert len(requests) == 1


async def test_unknown_city_is_not_fallback_to_default():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, json={}))
    ) as client:
        result = await weather._fetch_weather("No such city", client)

    assert result == {"status": "not_found", "location": "No such city"}


async def test_specific_city_is_used_instead_of_default():
    def handler(request):
        if request.url.host == "geocoding-api.open-meteo.com":
            assert request.url.params["name"] == "Paris, France"
            return httpx.Response(
                200, json={"results": [place("Paris", "Ile-de-France", "France")]}
            )
        return httpx.Response(200, json=forecast())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await weather._fetch_weather("Paris, France", client)

    assert result["status"] == "ok"
    assert result["location"]["name"] == "Paris"
    assert result["location"]["country"] == "France"


async def test_incomplete_weather_is_an_error():
    def handler(request):
        if request.url.host == "geocoding-api.open-meteo.com":
            return httpx.Response(200, json={"results": [place()]})
        return httpx.Response(200, json={"timezone": "Europe/Warsaw", "daily": {}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RuntimeError, match="incomplete weather data"):
            await weather._fetch_weather("Krakow", client)


async def test_missing_forecast_values_are_not_returned_as_complete():
    data = forecast()
    data["daily"]["temperature_2m_max"] = [10] * 6

    def handler(request):
        if request.url.host == "geocoding-api.open-meteo.com":
            return httpx.Response(200, json={"results": [place()]})
        return httpx.Response(200, json=data)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RuntimeError, match="incomplete weather data"):
            await weather._fetch_weather("Krakow", client)


async def test_provider_error_is_explicit():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _request: httpx.Response(503))
    ) as client:
        with pytest.raises(RuntimeError, match="Open-Meteo is unavailable"):
            await weather._fetch_weather("Krakow", client)


async def test_default_and_invalid_location(monkeypatch):
    seen = []

    async def fetch(location, _client):
        seen.append(location)
        return {"status": "ok"}

    monkeypatch.setattr(weather, "_fetch_weather", fetch)
    monkeypatch.delenv("WEATHER_DEFAULT_LOCATION", raising=False)
    await weather.get_weather()
    monkeypatch.setenv("WEATHER_DEFAULT_LOCATION", "Paris, France")
    await weather.get_weather()
    with pytest.raises(ValueError, match="Location must"):
        await weather.get_weather("x")

    assert seen == ["Krakow, Lesser Poland", "Paris, France"]


async def test_stdio_server_is_discovered_by_existing_mcp_manager(monkeypatch):
    config = MCPStdioServer(
        transport="stdio",
        name="weather",
        command=sys.executable,
        args=["-m", "app.mcp.weather"],
    )
    manager = mcp_service.MCPConnectionManager()
    monkeypatch.setattr(mcp_service.settings, "mcp_servers", [config])
    monkeypatch.setattr(mcp_service.settings, "mcp_auto_tools", ["weather/get_weather"])
    try:
        await manager.start()
        servers = manager.list_servers()
        assert len(servers) == 1
        assert servers[0].connected is True
        assert servers[0].tools[0].name == "weather/get_weather"
        assert servers[0].tools[0].auto_approved is True
        result = await manager.call_tool("weather/get_weather", {"location": "x"})
        assert result.is_error is True
    finally:
        await manager.stop()


async def test_tool_is_available_in_process():
    async with Client(weather.server) as client:
        result = await client.list_tools()

    assert [tool.name for tool in result.tools] == ["get_weather"]
