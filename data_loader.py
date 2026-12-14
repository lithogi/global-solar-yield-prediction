import re
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Any, Optional


_COUNTRY_NAME_OVERRIDES: dict[str, str] = {
    "united states of america": "United States",
    "united kingdom of great britain and northern ireland": "United Kingdom",
    "russian federation": "Russia",
    "korea (the republic of)": "South Korea",
    "korea, republic of": "South Korea",
    "korea (the democratic people's republic of)": "North Korea",
    "korea, democratic people's republic of": "North Korea",
    "iran (islamic republic of)": "Iran",
    "venezuela (bolivarian republic of)": "Venezuela",
    "bolivia (plurinational state of)": "Bolivia",
    "tanzania, the united republic of": "Tanzania",
    "tanzania, united republic of": "Tanzania",
    "moldova (the republic of)": "Moldova",
    "moldova, republic of": "Moldova",
    "syrian arab republic": "Syria",
    "lao people's democratic republic": "Laos",
    "viet nam": "Vietnam",
    "taiwan (province of china)": "Taiwan",
    "congo (the democratic republic of the)": "DR Congo",
    "brunei darussalam": "Brunei",
    "micronesia (federated states of)": "Micronesia",
    "palestine, state of": "Palestine",
}

_WATER_KEYWORDS: tuple[str, ...] = (
    "ocean",
    "sea",
    "gulf",
    "bay",
    "strait",
    "channel",
    "sound",
    "bight",
    "passage",
    "lagoon",
    "fjord",
    "basin",
)

_NOISE_PATTERNS: tuple[str, ...] = (
    "time zone",
    "exclusive economic zone",
    "high seas",
    "marine region",
    "marineregions",
    "plus code",
    "fips",
    "iso ",
)


def _clean_country_name(raw_name: str) -> str:
    """Normalize formal ISO-3166 country names (e.g. stripping trailing '(the)')."""
    cleaned = raw_name.strip()
    if not cleaned:
        return ""

    lower_raw = cleaned.lower()
    if lower_raw in _COUNTRY_NAME_OVERRIDES:
        return _COUNTRY_NAME_OVERRIDES[lower_raw]

    cleaned = re.sub(r"\s*\(the\)$", "", cleaned, flags=re.IGNORECASE).strip()
    return _COUNTRY_NAME_OVERRIDES.get(cleaned.lower(), cleaned)


def _is_noise_label(name: str, description: str = "") -> bool:
    """Filter out non-geographic metadata entries such as time zones, codes, or EEZs."""
    trimmed = name.strip()
    if not trimmed:
        return True

    upper = trimmed.upper()
    if upper.startswith("UTC") or upper.startswith("GMT"):
        return True
    if "/" in trimmed and " " not in trimmed:
        return True

    combined = f"{trimmed} {description}".lower()
    return any(pattern in combined for pattern in _NOISE_PATTERNS)


def format_reverse_geocode_payload(data: dict[str, Any]) -> Optional[str]:
    """
    Extract a fine-grained human-readable place name (City/Locality, State/Region,
    Country on land; specific Sea/Gulf/Bay/Ocean or Antarctica elsewhere) from a
    BigDataCloud reverse-geocode payload.
    """
    if not data or not isinstance(data, dict):
        return None

    country = _clean_country_name(str(data.get("countryName") or ""))
    city = str(data.get("city") or "").strip()
    locality = str(data.get("locality") or "").strip()
    subdivision = str(data.get("principalSubdivision") or "").strip()
    continent = str(data.get("continent") or "").strip()

    locality_info = data.get("localityInfo") or {}
    admin_items = sorted(
        locality_info.get("administrative") or [],
        key=lambda item: (item.get("adminLevel") or 0, item.get("order") or 0),
        reverse=True,
    )
    info_items = sorted(
        locality_info.get("informative") or [],
        key=lambda item: item.get("order") or 0,
        reverse=True,
    )

    # 1. Land & sovereign territory: assemble [City/Locality, Region/State, Country]
    if country:
        local_place = ""
        if city and not _is_noise_label(city):
            local_place = city
        elif locality and not _is_noise_label(locality):
            local_place = locality
        else:
            for item in admin_items:
                candidate = str(item.get("name") or "").strip()
                if (item.get("adminLevel") or 0) >= 6 and not _is_noise_label(
                    candidate, str(item.get("description") or "")
                ):
                    local_place = candidate
                    break

        region = subdivision if (subdivision and not _is_noise_label(subdivision)) else ""
        if not region:
            for item in admin_items:
                level = item.get("adminLevel") or 0
                candidate = str(item.get("name") or "").strip()
                if 3 <= level <= 5 and not _is_noise_label(
                    candidate, str(item.get("description") or "")
                ):
                    region = _clean_country_name(candidate)
                    break

        parts: list[str] = []
        seen: set[str] = set()
        for part in (local_place, region, country):
            norm = part.strip().lower()
            if norm and norm not in seen:
                seen.add(norm)
                parts.append(part.strip())

        return ", ".join(parts) if parts else country

    # 2. Antarctica (no sovereign countryName)
    if continent.lower() == "antarctica":
        if locality and not _is_noise_label(locality) and locality.lower() != "antarctica":
            return f"{locality}, Antarctica"
        return "Antarctica"

    # 3. Oceans, seas, gulfs, bays, and international waters
    for item in info_items:
        name = str(item.get("name") or "").strip()
        desc = str(item.get("description") or "").strip()
        if _is_noise_label(name, desc):
            continue
        if "undersea" in desc.lower():
            continue
        combined = f"{name} {desc}".lower()
        if any(keyword in combined for keyword in _WATER_KEYWORDS):
            return name

    if locality and not _is_noise_label(locality):
        return locality

    for item in info_items:
        name = str(item.get("name") or "").strip()
        desc = str(item.get("description") or "").strip()
        if not _is_noise_label(name, desc) and desc.lower() != "continent":
            return name

    if continent:
        return continent

    if "latitude" in data and "longitude" in data:
        return "International Waters"

    return None


def reverse_geocode_location(lat: float, lon: float, timeout: int = 4) -> str:
    """
    Resolve latitude and longitude into a human-readable location or water body
    using the keyless BigDataCloud Client Reverse Geocoding API.
    """
    if not (-90.0 <= lat <= 90.0):
        raise ValueError(f"Latitude must be between -90 and 90. Received: {lat}")

    norm_lon = normalize_longitude(lon)
    url = "https://api.bigdatacloud.net/data/reverse-geocode-client"
    params = {
        "latitude": lat,
        "longitude": norm_lon,
        "localityLanguage": "en",
    }

    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    label = format_reverse_geocode_payload(response.json())
    if not label:
        raise ValueError("Reverse geocoding API returned no usable location metadata.")
    return label


def normalize_longitude(lon: float) -> float:
    """
    Normalize longitude to [-180.0, 180.0] using modulo arithmetic.
    Wraps coordinates that exceed +/- 180 degrees when users pan across the antimeridian.
    """
    wrapped = ((lon + 180.0) % 360.0) - 180.0
    return 180.0 if wrapped == -180.0 and lon > 0 else wrapped


def fetch_nasa_data(
    lat: float,
    lon: float,
    years: int = 5,
    timeout: int = 60
) -> pd.DataFrame:
    """
    Fetch daily historical meteorological data from the NASA POWER API.
    
    Parameters:
    -----------
    lat : float
        Latitude in decimal degrees (-90.0 to 90.0).
    lon : float
        Longitude in decimal degrees (-180.0 to 180.0).
    years : int, default 5
        Number of historical years of daily data to retrieve.
    timeout : int, default 60
        Request timeout in seconds.
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with a DatetimeIndex ('Date') containing:
        - 'ALLSKY_SFC_SW_DWN': All Sky Surface Shortwave Downward Irradiance (kW-hr/m^2/day)
        - 'T2M': Temperature at 2 Meters (°C)
    """
    if not (-90.0 <= lat <= 90.0):
        raise ValueError(f"Latitude must be between -90 and 90. Received: {lat}")
    if not (-180.0 <= lon <= 180.0):
        raise ValueError(f"Longitude must be between -180 and 180. Received: {lon}")
    if years <= 0:
        raise ValueError("Years must be a positive integer.")

    end_date = datetime.now()
    start_date = end_date - timedelta(days=years * 365)

    base_url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {
        "parameters": "ALLSKY_SFC_SW_DWN,T2M",
        "community": "RE",
        "longitude": lon,
        "latitude": lat,
        "start": start_date.strftime("%Y%m%d"),
        "end": end_date.strftime("%Y%m%d"),
        "format": "JSON",
    }

    response = requests.get(base_url, params=params, timeout=timeout)
    response.raise_for_status()
    data = response.json()

    header = data.get("header", {})
    fill_value = header.get("fill_value", -999.0)
    parameters_data = data.get("properties", {}).get("parameter", {})

    if not parameters_data or "ALLSKY_SFC_SW_DWN" not in parameters_data:
        raise ValueError("NASA POWER API response did not contain expected parameter data.")

    df = pd.DataFrame(parameters_data)
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df.index.name = "Date"

    # Replace NASA missing fill values (-999.0) with NaN
    df = df.replace(fill_value, np.nan)

    # Drop missing rows
    df = df.dropna()

    return df
