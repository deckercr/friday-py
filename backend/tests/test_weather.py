import httpx
import pytest

from app.tools import ToolBox, ToolContext, ToolFailed
from app.llm import ToolCall
from app.tools.weather import OpenMeteo, describe_code, weather_tool

CTX = ToolContext()

FORECAST = {
    "current": {"temperature_2m": 71.6, "apparent_temperature": 69.4, "weather_code": 2, "wind_speed_10m": 8.5},
    "daily": {
        "time": ["2026-12-23", "2026-12-24", "2026-12-25", "2026-12-26", "2026-12-27", "2026-12-28", "2026-12-29"],
        "weather_code": [63, 0, 71, 3, 45, 95, 1],
        "temperature_2m_max": [75.4, 70, 60, 61, 62, 63, 64],
        "temperature_2m_min": [55.5, 50, 40, 41, 42, 43, 44],
        "precipitation_probability_max": [80, 0, 20, 10, 5, 90, 0],
    },
}
HOME = {"name": "Chicago, Illinois, United States", "latitude": 41.85, "longitude": -87.65}


class FakeSettings:
    def __init__(self, home=HOME, temperature="f", wind="mph"):
        self.data = {"home": home, "temperature": temperature, "wind": wind}

    def get(self):
        return dict(self.data)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _client(handler=None, clock=None):
    requests = []

    def default(request):
        requests.append(request)
        return httpx.Response(200, json=FORECAST)

    def wrapped(request):
        requests.append(request)
        return handler(request)

    transport = httpx.MockTransport(wrapped if handler else default)
    kwargs = {"clock": clock} if clock else {}
    return OpenMeteo(transport=transport, **kwargs), requests


def _run(settings, client, **args):
    return weather_tool(settings, client).handler(args, CTX)


def test_tool_shape():
    tool = weather_tool(FakeSettings(), _client()[0])
    assert tool.name == "weather" and tool.note == "checked the weather"
    assert tool.parameters["properties"]["when"]["enum"] == ["now", "today", "tomorrow", "week"]
    assert tool.parameters["properties"]["place"]["type"] == "string" and "required" not in tool.parameters
    assert not tool.changes_state


def test_now_imperial_is_default():
    client, requests = _client()
    assert _run(FakeSettings(), client) == (
        "Chicago, Illinois, United States: partly cloudy, 72°F (feels like 69°F), wind 8 mph."
    )
    params = requests[0].url.params
    assert str(requests[0].url).startswith("https://api.open-meteo.com/v1/forecast")
    assert params["current"] == "temperature_2m,apparent_temperature,weather_code,wind_speed_10m"
    assert params["daily"] == "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"
    assert params["timezone"] == "auto" and params["forecast_days"] == "7"
    assert params["temperature_unit"] == "fahrenheit" and params["wind_speed_unit"] == "mph"


def test_today_and_tomorrow():
    client, _ = _client()
    assert _run(FakeSettings(), client, when="today") == (
        "Chicago, Illinois, United States today: rain, high 75°F, low 56°F, 80% chance of precipitation."
    )
    assert _run(FakeSettings(), client, when="tomorrow") == (
        "Chicago, Illinois, United States tomorrow: clear, high 70°F, low 50°F, 0% chance of precipitation."
    )


def test_week():
    client, _ = _client()
    out = _run(FakeSettings(), client, when="week")
    assert out.startswith("Wednesday: rain, high 75°F, low 56°F, 80% chance of precipitation. Thursday: clear, ")
    assert out.endswith("Tuesday: mainly clear, high 64°F, low 44°F, 0% chance of precipitation.")
    assert out.count("chance of precipitation.") == 7 and "\n" not in out


def test_metric():
    client, requests = _client()
    out = _run(FakeSettings(temperature="c", wind="kmh"), client)
    assert out.endswith("°C (feels like 69°C), wind 8 km/h.")
    assert "temperature_unit" not in requests[0].url.params
    assert "wind_speed_unit" not in requests[0].url.params


def test_degrees_and_wind_are_apart():
    client, requests = _client()
    out = _run(FakeSettings(temperature="c", wind="mph"), client)
    assert out.endswith("°C (feels like 69°C), wind 8 mph.")
    assert "temperature_unit" not in requests[0].url.params and requests[0].url.params["wind_speed_unit"] == "mph"
    out = _run(FakeSettings(temperature="f", wind="kmh"), client)
    assert out.endswith("°F (feels like 69°F), wind 8 km/h.")
    assert requests[1].url.params["temperature_unit"] == "fahrenheit" and "wind_speed_unit" not in requests[1].url.params
    _run(FakeSettings(temperature="c", wind="mph"), client)
    assert len(requests) == 2  # each pair is kept apart


def test_no_home():
    client, requests = _client()
    with pytest.raises(ToolFailed, match="^No home location is set. Ask the user to set it in Settings, under Weather.$"):
        _run(FakeSettings(home=None), client)
    assert requests == []


def test_cache_window():
    clock = Clock()
    client, requests = _client(clock=clock)
    settings = FakeSettings()
    _run(settings, client)
    clock.t = 600
    _run(settings, client)
    assert len(requests) == 1
    clock.t = 601
    _run(settings, client)
    assert len(requests) == 2
    _run(FakeSettings(temperature="c", wind="kmh"), client)
    assert len(requests) == 3


def test_failures_become_a_sentence():
    said = "The weather service didn't answer."

    def server_error(request):
        return httpx.Response(500)

    def timeout(request):
        raise httpx.ReadTimeout("slow")

    def garbage(request):
        return httpx.Response(200, json={"nope": 1})

    def notjson(request):
        return httpx.Response(200, text="<html>")

    for handler in (server_error, timeout, garbage, notjson):
        client, _ = _client(handler)
        with pytest.raises(ToolFailed, match=said):
            _run(FakeSettings(), client)


@pytest.mark.parametrize("code,words", [
    (0, "clear"), (1, "mainly clear"), (2, "partly cloudy"), (3, "overcast"), (45, "fog"), (48, "fog"),
    (53, "drizzle"), (63, "rain"), (73, "snow"), (81, "rain showers"), (86, "snow showers"),
    (96, "thunderstorm"), (1234, "unknown conditions"),
])
def test_describe_code(code, words):
    assert describe_code(code) == words


def test_search():
    def handler(request):
        assert str(request.url).startswith("https://geocoding-api.open-meteo.com/v1/search")
        assert request.url.params["name"] == "Chicago"
        return httpx.Response(200, json={"results": [
            {"name": "Chicago", "admin1": "Illinois", "country": "United States", "latitude": 41.85, "longitude": -87.65},
            {"name": "Paris", "country": "France", "latitude": 48.85, "longitude": 2.35},
            {"name": "Nowhere", "latitude": 1.0, "longitude": 2.0},
        ] + [{"name": f"X{i}", "latitude": 0, "longitude": 0} for i in range(5)]})

    client, _ = _client(handler)
    found = client.search("Chicago")
    assert len(found) == 5
    assert found[0] == {"name": "Chicago, Illinois, United States", "latitude": 41.85, "longitude": -87.65}
    assert found[1]["name"] == "Paris, France" and found[2]["name"] == "Nowhere"


def test_search_without_results_and_on_failure():
    client, _ = _client(lambda r: httpx.Response(200, json={}))
    assert client.search("zzzz") == []
    client, _ = _client(lambda r: httpx.Response(500))
    with pytest.raises(Exception):
        client.search("zzzz")


def test_failures_are_reported_as_tool_errors():
    box = ToolBox([weather_tool(FakeSettings(home=None), _client()[0])])
    assert box.run_with_status(ToolCall("1", "weather", "{}"), CTX) == (
        "No home location is set. Ask the user to set it in Settings, under Weather.", "error")

    client, _ = _client(lambda request: httpx.Response(500))
    box = ToolBox([weather_tool(FakeSettings(), client)])
    assert box.run_with_status(ToolCall("1", "weather", "{}"), CTX) == (
        "The weather service didn't answer.", "error")


def _with_nulls(**changes):
    import copy

    data = copy.deepcopy(FORECAST)
    for path, value in changes.items():
        section, key = path.split("__")
        if section == "daily":
            data["daily"][key][0] = value
        else:
            data["current"][key] = value
    return data


def test_null_forecast_values_leave_out_just_that_part():
    def serve(data):
        client, _ = _client(lambda request: httpx.Response(200, json=data))
        return client

    out = _run(FakeSettings(), serve(_with_nulls(daily__precipitation_probability_max=None)), when="today")
    assert out == "Chicago, Illinois, United States today: rain, high 75°F, low 56°F."
    out = _run(FakeSettings(), serve(_with_nulls(daily__weather_code=None)), when="today")
    assert out.startswith("Chicago, Illinois, United States today: unknown conditions, high 75°F")
    out = _run(FakeSettings(), serve(_with_nulls(daily__temperature_2m_max=None)), when="today")
    assert out == "Chicago, Illinois, United States today: rain, low 56°F, 80% chance of precipitation."
    out = _run(FakeSettings(), serve(_with_nulls(daily__temperature_2m_min=None)), when="today")
    assert out == "Chicago, Illinois, United States today: rain, high 75°F, 80% chance of precipitation."
    out = _run(FakeSettings(), serve(_with_nulls(current__apparent_temperature=None, current__wind_speed_10m=None)))
    assert out == "Chicago, Illinois, United States: partly cloudy, 72°F."
    out = _run(FakeSettings(), serve(_with_nulls(current__temperature_2m=None, current__weather_code=None)))
    assert out == "Chicago, Illinois, United States: unknown conditions, feels like 69°F, wind 8 mph."


def _places(request):
    if "geocoding" in str(request.url):
        assert request.url.params["name"] == "Ames"
        return httpx.Response(200, json={"results": [
            {"name": "Ames", "admin1": "Oklahoma", "country": "United States", "latitude": 36.2, "longitude": -98.2},
            {"name": "Ames", "admin1": "Iowa", "country": "United States", "latitude": 42.0, "longitude": -93.6}]})
    asked.append(request.url.params["latitude"])
    return httpx.Response(200, json=FORECAST)


asked: list[str] = []


@pytest.mark.parametrize("place,latitude,said", [
    ("Ames, Iowa", "42.0", "Ames, Iowa, United States: partly cloudy"), ("Ames", "36.2", "Ames, Oklahoma"), (" ", "41.85", "Chicago"),
])
def test_another_place(place, latitude, said):
    asked.clear()
    tool = weather_tool(FakeSettings(), OpenMeteo(transport=httpx.MockTransport(_places)))
    assert tool.handler({"place": place}, CTX).startswith(said) and asked == [latitude]


def test_another_place_needs_no_home_and_may_not_exist():
    tool = weather_tool(FakeSettings(home=None), OpenMeteo(transport=httpx.MockTransport(_places)))
    assert "Iowa" in tool.handler({"place": "Ames, Iowa", "when": "today"}, CTX)
    with pytest.raises(ToolFailed, match="No place called Ames, France"):
        tool.handler({"place": "Ames, France"}, CTX)


def test_another_place_has_time_for_both_lookups():
    from app.tools.weather import TIMEOUT
    assert weather_tool(FakeSettings(), _client()[0]).timeout_s > 2 * TIMEOUT
