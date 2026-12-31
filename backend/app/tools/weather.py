import time
from datetime import date

import httpx

from app.tools import Tool, ToolContext, ToolFailed

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
CACHE_SECONDS = 600
TIMEOUT = 5.0
NO_HOME = "No home location is set. Ask the user to set it in Settings, under Weather."
NO_ANSWER = "The weather service didn't answer."

_CODES = [
    (range(0, 1), "clear"),
    (range(1, 2), "mainly clear"),
    (range(2, 3), "partly cloudy"),
    (range(3, 4), "overcast"),
    (range(45, 49), "fog"),
    (range(51, 58), "drizzle"),
    (range(61, 68), "rain"),
    (range(71, 78), "snow"),
    (range(80, 83), "rain showers"),
    (range(85, 87), "snow showers"),
    (range(95, 100), "thunderstorm"),
]


def describe_code(code: int | None) -> str:
    for codes, words in _CODES:
        if code in codes:
            return words
    return "unknown conditions"


class OpenMeteo:
    def __init__(self, transport: httpx.BaseTransport | None = None, clock=time.monotonic):
        self._transport = transport
        self._clock = clock
        self._cache: dict = {}

    def _get(self, url: str, params: dict) -> dict:
        with httpx.Client(timeout=TIMEOUT, transport=self._transport) as http:
            response = http.get(url, params=params)
            response.raise_for_status()
            return response.json()

    def forecast(self, lat: float, lon: float, temperature: str, wind: str) -> dict:
        key = (round(lat, 3), round(lon, 3), temperature, wind)
        hit = self._cache.get(key)
        now = self._clock()
        if hit is not None and now - hit[0] <= CACHE_SECONDS:
            return hit[1]
        params = {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "timezone": "auto",
            "forecast_days": 7,
        }
        if temperature == "f":
            params["temperature_unit"] = "fahrenheit"
        if wind == "mph":
            params["wind_speed_unit"] = "mph"
        data = self._get(FORECAST_URL, params)
        self._cache[key] = (now, data)
        return data

    def search(self, name: str) -> list[dict]:
        data = self._get(GEOCODING_URL, {"name": name, "count": 5, "language": "en", "format": "json"})
        found = []
        for item in (data.get("results") or [])[:5]:
            parts = [item.get(k) for k in ("name", "admin1", "country")]
            found.append({
                "name": ", ".join(p for p in parts if p),
                "latitude": float(item["latitude"]),
                "longitude": float(item["longitude"]),
            })
        return found

    def place(self, name: str) -> dict | None:
        """The place meant by "Ames" or "Ames, Iowa": the service only knows a
        town's own name, so the rest picks among the towns it finds."""
        town, *rest = [part.strip() for part in name.split(",") if part.strip()] or [""]
        found = self.search(town) if town else []
        for spot in found:
            if all(part.lower() in spot["name"].lower() for part in rest):
                return spot
        return None


def _num(value) -> int | None:
    return None if value is None else round(value)


def _day(daily: dict, i: int) -> str:
    parts = [describe_code(daily["weather_code"][i])]
    high, low = _num(daily["temperature_2m_max"][i]), _num(daily["temperature_2m_min"][i])
    if high is not None:
        parts.append(f"high {high}°{{t}}")
    if low is not None:
        parts.append(f"low {low}°{{t}}")
    rain = _num(daily["precipitation_probability_max"][i])
    if rain is not None:
        parts.append(f"{rain}% chance of precipitation")
    return ", ".join(parts) + "."


def _report(data: dict, name: str, when: str, temperature: str, wind: str) -> str:
    degree, speed = temperature.upper(), "mph" if wind == "mph" else "km/h"
    if when == "now":
        cur = data["current"]
        temp, feels, blows = (_num(cur["temperature_2m"]), _num(cur["apparent_temperature"]),
                             _num(cur["wind_speed_10m"]))
        warm = ""
        if temp is not None:
            warm = f"{temp}°{degree}"
        if feels is not None:
            warm += f" (feels like {feels}°{degree})" if warm else f"feels like {feels}°{degree}"
        parts = [describe_code(cur["weather_code"])]
        if warm:
            parts.append(warm)
        if blows is not None:
            parts.append(f"wind {blows} {speed}")
        return f"{name}: " + ", ".join(parts) + "."
    daily = data["daily"]
    if when == "week":
        lines = []
        for i, day in enumerate(daily["time"][:7]):
            weekday = date.fromisoformat(day).strftime("%A")
            lines.append(f"{weekday}: {_day(daily, i).format(t=degree)}")
        return " ".join(lines)
    i = 0 if when == "today" else 1
    return f"{name} {when}: {_day(daily, i).format(t=degree)}"


def weather_tool(settings, client: OpenMeteo) -> Tool:
    def handler(args: dict, ctx: ToolContext) -> str:
        when = args.get("when", "now")
        current = settings.get()
        home = current.get("home")
        where = (args.get("place") or "").strip()
        if not home and not where:
            raise ToolFailed(NO_HOME)
        units = current.get("temperature", "f"), current.get("wind", "mph")
        try:
            if where:
                home = client.place(where)
                if home is None:
                    raise ToolFailed(f"No place called {where[:60]} was found. Ask which town and state or country.")
            data = client.forecast(home["latitude"], home["longitude"], *units)
            return _report(data, home["name"], when, *units)
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
            raise ToolFailed(NO_ANSWER)

    return Tool(
        name="weather",
        description="Get the weather now, today, tomorrow, or for the next 7 days: at the user's home, or at another place if they name one.",
        parameters={
            "type": "object",
            "properties": {"when": {"type": "string", "enum": ["now", "today", "tomorrow", "week"]},
                           "place": {"type": "string", "description": "Only for somewhere other than home, as 'Town, State' or 'Town, Country'."}},
        },
        handler=handler,
        timeout_s=2 * TIMEOUT + 2,  # another place takes two requests
        note="checked the weather",
    )
