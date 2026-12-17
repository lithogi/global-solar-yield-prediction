import unittest
from unittest.mock import patch, MagicMock
import pandas as pd
import numpy as np

from data_loader import (
    fetch_nasa_data,
    format_reverse_geocode_payload,
    normalize_longitude,
    reverse_geocode_location,
)


class TestDataLoader(unittest.TestCase):

    def test_normalize_longitude(self):
        # Coordinates within [-180, 180] remain unchanged
        self.assertEqual(normalize_longitude(0.0), 0.0)
        self.assertEqual(normalize_longitude(45.5), 45.5)
        self.assertEqual(normalize_longitude(-45.5), -45.5)
        self.assertEqual(normalize_longitude(180.0), 180.0)
        self.assertEqual(normalize_longitude(-180.0), -180.0)

        # Positive wrapping (> 180)
        self.assertAlmostEqual(normalize_longitude(190.0), -170.0)
        self.assertAlmostEqual(normalize_longitude(360.0), 0.0)
        self.assertAlmostEqual(normalize_longitude(540.0), 180.0)
        self.assertAlmostEqual(normalize_longitude(550.0), -170.0)

        # Negative wrapping (< -180)
        self.assertAlmostEqual(normalize_longitude(-190.0), 170.0)
        self.assertAlmostEqual(normalize_longitude(-360.0), 0.0)
        self.assertAlmostEqual(normalize_longitude(-540.0), -180.0)
        self.assertAlmostEqual(normalize_longitude(-550.0), 170.0)

    def test_coordinate_validation(self):
        with self.assertRaises(ValueError):
            fetch_nasa_data(lat=95.0, lon=0.0)
        with self.assertRaises(ValueError):
            fetch_nasa_data(lat=-95.0, lon=0.0)
        with self.assertRaises(ValueError):
            fetch_nasa_data(lat=0.0, lon=190.0)
        with self.assertRaises(ValueError):
            fetch_nasa_data(lat=0.0, lon=-190.0)
        with self.assertRaises(ValueError):
            fetch_nasa_data(lat=0.0, lon=0.0, years=0)

    @patch("data_loader.requests.get")
    def test_mocked_fetch_nasa_data(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "header": {"fill_value": -999.0},
            "properties": {
                "parameter": {
                    "ALLSKY_SFC_SW_DWN": {
                        "20230101": 3.5,
                        "20230102": -999.0,
                        "20230103": 4.1
                    },
                    "T2M": {
                        "20230101": 15.2,
                        "20230102": 14.8,
                        "20230103": 16.0
                    }
                }
            }
        }
        mock_get.return_value = mock_response

        df = fetch_nasa_data(lat=40.7128, lon=-74.0060, years=1)

        self.assertIsInstance(df, pd.DataFrame)
        self.assertIsInstance(df.index, pd.DatetimeIndex)
        self.assertListEqual(df.columns.tolist(), ["ALLSKY_SFC_SW_DWN", "T2M"])
        # Row 20230102 had -999.0 for irradiance and should have been dropped
        self.assertEqual(len(df), 2)
        self.assertEqual(df.loc[pd.Timestamp("2023-01-01"), "ALLSKY_SFC_SW_DWN"], 3.5)
        self.assertEqual(df.loc[pd.Timestamp("2023-01-01"), "T2M"], 15.2)

    def test_format_reverse_geocode_land_and_deduplication(self):
        # City + State + UN formal country suffix "(the)"
        us_payload = {
            "city": "Phoenix",
            "locality": "Phoenix",
            "principalSubdivision": "Arizona",
            "countryName": "United States of America (the)",
        }
        self.assertEqual(
            format_reverse_geocode_payload(us_payload),
            "Phoenix, Arizona, United States",
        )

        # City-state deduplication
        sg_payload = {
            "city": "Singapore",
            "locality": "Central Area",
            "principalSubdivision": "Singapore",
            "countryName": "Singapore",
        }
        self.assertEqual(format_reverse_geocode_payload(sg_payload), "Singapore")

        # Rural / desert location without city falls back to locality + region + country
        desert_payload = {
            "city": "",
            "locality": "San Pedro de Atacama",
            "principalSubdivision": "Antofagasta",
            "countryName": "Chile",
        }
        self.assertEqual(
            format_reverse_geocode_payload(desert_payload),
            "San Pedro de Atacama, Antofagasta, Chile",
        )

    def test_format_reverse_geocode_oceans_seas_and_antarctica(self):
        # Specific sea nested inside broader ocean, ignoring time zones, EEZ, and undersea features
        sea_payload = {
            "latitude": 35.5,
            "longitude": 18.0,
            "countryName": "",
            "city": "",
            "principalSubdivision": "",
            "locality": "Mediterranean Sea",
            "localityInfo": {
                "informative": [
                    {"name": "Atlantic Ocean", "description": "ocean", "order": 1},
                    {"name": "UTC+01:00", "description": "time zone", "order": 2},
                    {"name": "Mediterranean Sea", "description": "sea", "order": 3},
                    {"name": "Ionian Sea", "description": "sea", "order": 4},
                    {"name": "Hellenic Trench", "description": "undersea trench", "order": 5},
                    {
                        "name": "Italian Exclusive Economic Zone",
                        "description": "exclusive economic zone",
                        "order": 6,
                    },
                ]
            },
        }
        self.assertEqual(format_reverse_geocode_payload(sea_payload), "Ionian Sea")

        # Open ocean fallback when only locality / ocean informative entry exists
        ocean_payload = {
            "latitude": -25.0,
            "longitude": -135.0,
            "countryName": "",
            "locality": "South Pacific Ocean",
            "localityInfo": {
                "informative": [
                    {"name": "Etc/GMT+9", "description": "IANA time zone", "order": 2},
                    {"name": "South Pacific Ocean", "description": "ocean", "order": 1},
                ]
            },
        }
        self.assertEqual(format_reverse_geocode_payload(ocean_payload), "South Pacific Ocean")

        # Antarctica region
        antarctica_payload = {
            "latitude": -75.0,
            "longitude": 10.0,
            "continent": "Antarctica",
            "countryName": "",
            "locality": "Queen Maud Land",
        }
        self.assertEqual(
            format_reverse_geocode_payload(antarctica_payload),
            "Queen Maud Land, Antarctica",
        )

    @patch("data_loader.requests.get")
    def test_mocked_reverse_geocode_location(self, mock_get):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "city": "Seville",
            "principalSubdivision": "Andalusia",
            "countryName": "Spain",
        }
        mock_get.return_value = mock_response

        label = reverse_geocode_location(lat=37.3891, lon=-365.9845)
        self.assertEqual(label, "Seville, Andalusia, Spain")

        # Ensure longitude was wrapped into [-180, 180] before calling API
        called_params = mock_get.call_args.kwargs["params"]
        self.assertAlmostEqual(called_params["longitude"], -5.9845)

        with self.assertRaises(ValueError):
            reverse_geocode_location(lat=91.0, lon=0.0)


if __name__ == "__main__":
    unittest.main()
