#!/usr/bin/env python
"""
NASA API Data Collector for Real-time Environmental Data
Fetches MODIS, VIIRS, and other NASA datasets via APIs
"""

import requests
import numpy as np
import pandas as pd
import json
from datetime import datetime, timedelta
from pathlib import Path
import logging
import time

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class NASAAPICollector:
    """Collect real-time environmental data from NASA APIs."""

    def __init__(self, api_key=None):
        """Initialize NASA API collector.

        Args:
            api_key: NASA API key (register at https://api.nasa.gov/)
                    If None, will use DEMO_KEY with limited requests
        """
        self.api_key = api_key or "DEMO_KEY"
        self.base_url = "https://api.nasa.gov"

        # API endpoints
        self.endpoints = {
            'modis_fires': '/planetary/earth/assets',
            'viirs_fires': 'https://firms.modaps.eosdis.nasa.gov/api/area/csv',
            'earth_imagery': '/planetary/earth/imagery',
            'landsat': '/planetary/earth/assets'
        }

        # Study regions coordinates [lon_min, lat_min, lon_max, lat_max]
        self.regions = {
            'amazon': [-74, -10, -50, 5],
            'california': [-125, 32, -114, 42],
            'congo_basin': [10, -10, 30, 10],
            'australia': [140, -40, 155, -28],
            'siberia': [60, 50, 120, 70],
            'indonesia': [95, -10, 140, 5]
        }

    def get_earth_imagery(self, lat, lon, date=None, dim=0.5):
        """Get Landsat imagery for specific coordinates."""
        if date is None:
            date = datetime.now().strftime('%Y-%m-%d')

        url = f"{self.base_url}/planetary/earth/imagery"
        params = {
            'lon': lon,
            'lat': lat,
            'date': date,
            'dim': dim,
            'api_key': self.api_key
        }

        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()

            # Save image
            output_dir = Path("data/realtime/nasa_imagery")
            output_dir.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"landsat_{lat}_{lon}_{date}_{timestamp}.jpg"
            filepath = output_dir / filename

            with open(filepath, 'wb') as f:
                f.write(response.content)

            logger.info(f"Downloaded Earth imagery: {filepath}")
            return str(filepath)

        except Exception as e:
            logger.error(f"Error downloading Earth imagery: {e}")
            return None

    def get_active_fires(self, region_name, days_back=1):
        """Get active fire data from VIIRS/MODIS.

        Args:
            region_name: Name of region to monitor
            days_back: Number of days to look back for fire data
        """
        if region_name not in self.regions:
            raise ValueError(f"Region {region_name} not found")

        coords = self.regions[region_name]
        area_coords = f"{coords[0]},{coords[1]},{coords[2]},{coords[3]}"

        # FIRMS API for VIIRS active fires
        firms_key = "b4bb6aed9e7d4ac2f56aff1b726e4c8b"  # Public demo key

        url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{firms_key}/VIIRS_SNPP_NRT/{area_coords}/{days_back}"

        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()

            if response.text.strip():
                # Parse CSV data
                from io import StringIO
                df = pd.read_csv(StringIO(response.text))

                if not df.empty:
                    # Save fire data
                    output_dir = Path("data/realtime/fires")
                    output_dir.mkdir(parents=True, exist_ok=True)

                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    filename = f"fires_{region_name}_{timestamp}.csv"
                    filepath = output_dir / filename

                    df.to_csv(filepath, index=False)

                    logger.info(f"Found {len(df)} active fires in {region_name}")
                    logger.info(f"Fire data saved to: {filepath}")

                    # Create summary
                    summary = {
                        'region': region_name,
                        'collection_time': datetime.now().isoformat(),
                        'fire_count': len(df),
                        'date_range': f"{df['acq_date'].min()} to {df['acq_date'].max()}",
                        'max_confidence': float(df['confidence'].max()),
                        'avg_brightness': float(df['brightness'].mean()),
                        'data_file': str(filepath)
                    }

                    return summary
                else:
                    logger.info(f"No active fires found in {region_name}")
                    return {'region': region_name, 'fire_count': 0}
            else:
                logger.info(f"No fire data available for {region_name}")
                return {'region': region_name, 'fire_count': 0}

        except Exception as e:
            logger.error(f"Error getting fire data: {e}")
            return None

    def get_air_quality_data(self, lat, lon):
        """Get air quality data from NASA's air quality API."""
        # Using OpenAQ API as NASA's air quality data is not directly available
        url = "https://api.openaq.org/v2/latest"
        params = {
            'coordinates': f"{lat},{lon}",
            'radius': 50000,  # 50km radius
            'limit': 100
        }

        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()

            data = response.json()

            if data['results']:
                # Process air quality measurements
                measurements = []
                for result in data['results']:
                    for measurement in result['measurements']:
                        measurements.append({
                            'location': result['location'],
                            'city': result['city'],
                            'country': result['country'],
                            'parameter': measurement['parameter'],
                            'value': measurement['value'],
                            'unit': measurement['unit'],
                            'last_updated': measurement['lastUpdated']
                        })

                df = pd.DataFrame(measurements)

                # Save data
                output_dir = Path("data/realtime/air_quality")
                output_dir.mkdir(parents=True, exist_ok=True)

                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f"air_quality_{lat}_{lon}_{timestamp}.csv"
                filepath = output_dir / filename

                df.to_csv(filepath, index=False)

                logger.info(f"Air quality data saved to: {filepath}")
                return str(filepath)
            else:
                logger.info(f"No air quality data found near {lat}, {lon}")
                return None

        except Exception as e:
            logger.error(f"Error getting air quality data: {e}")
            return None

    def get_weather_data(self, lat, lon):
        """Get current weather data."""
        # Using OpenWeatherMap API (requires free API key)
        # For demo purposes, we'll use a public weather API

        url = f"https://api.open-meteo.com/v1/forecast"
        params = {
            'latitude': lat,
            'longitude': lon,
            'current_weather': 'true',
            'hourly': 'temperature_2m,precipitation,cloudcover,windspeed_10m',
            'timezone': 'auto'
        }

        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()

            data = response.json()

            # Save weather data
            output_dir = Path("data/realtime/weather")
            output_dir.mkdir(parents=True, exist_ok=True)

            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"weather_{lat}_{lon}_{timestamp}.json"
            filepath = output_dir / filename

            with open(filepath, 'w') as f:
                json.dump(data, f, indent=2)

            logger.info(f"Weather data saved to: {filepath}")
            return str(filepath)

        except Exception as e:
            logger.error(f"Error getting weather data: {e}")
            return None

    def collect_comprehensive_data(self, region_name):
        """Collect all available real-time data for a region."""
        logger.info(f"Collecting comprehensive NASA/environmental data for {region_name}")

        if region_name not in self.regions:
            raise ValueError(f"Region {region_name} not found")

        coords = self.regions[region_name]
        center_lat = (coords[1] + coords[3]) / 2
        center_lon = (coords[0] + coords[2]) / 2

        results = {}

        # Collect fire data
        logger.info("Getting active fire data...")
        fire_data = self.get_active_fires(region_name)
        results['fires'] = fire_data

        # Add delay to respect API rate limits
        time.sleep(1)

        # Collect air quality data
        logger.info("Getting air quality data...")
        air_quality_file = self.get_air_quality_data(center_lat, center_lon)
        results['air_quality'] = air_quality_file

        time.sleep(1)

        # Collect weather data
        logger.info("Getting weather data...")
        weather_file = self.get_weather_data(center_lat, center_lon)
        results['weather'] = weather_file

        time.sleep(1)

        # Try to get Earth imagery (may fail with DEMO_KEY due to rate limits)
        try:
            logger.info("Getting Earth imagery...")
            imagery_file = self.get_earth_imagery(center_lat, center_lon)
            results['imagery'] = imagery_file
        except Exception as e:
            logger.warning(f"Could not get Earth imagery: {e}")
            results['imagery'] = None

        # Save collection summary
        summary = {
            'region': region_name,
            'coordinates': {
                'center_lat': center_lat,
                'center_lon': center_lon,
                'bounds': coords
            },
            'collection_time': datetime.now().isoformat(),
            'data_collected': results
        }

        output_dir = Path(f"data/realtime/{region_name}")
        output_dir.mkdir(parents=True, exist_ok=True)

        summary_file = output_dir / 'nasa_data_summary.json'
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

        logger.info(f"NASA data collection completed for {region_name}")
        logger.info(f"Summary saved to: {summary_file}")

        return results

def main():
    """Demo script to collect NASA/environmental data."""
    print("🛰️  NASA Environmental Data Collector")
    print("=" * 50)

    # Note: For production use, get a free API key at https://api.nasa.gov/
    collector = NASAAPICollector()

    # Available regions
    regions = list(collector.regions.keys())
    print(f"Available regions: {', '.join(regions)}")

    # Collect data for Amazon region
    region = 'amazon'
    print(f"\n📡 Collecting environmental data for {region}...")

    try:
        results = collector.collect_comprehensive_data(region)

        print(f"\n✅ Collection Results for {region}:")

        if results.get('fires'):
            fire_count = results['fires'].get('fire_count', 0)
            print(f"  🔥 Active Fires: {fire_count} detected")

        if results.get('air_quality'):
            print(f"  🌬️  Air Quality: Data collected")

        if results.get('weather'):
            print(f"  🌤️  Weather: Current conditions collected")

        if results.get('imagery'):
            print(f"  📸 Earth Imagery: Downloaded")

        print(f"\n📁 Data saved to: data/realtime/{region}/")
        print("\n🔑 API Usage Notes:")
        print("  • Using DEMO_KEY - limited to 1000 requests/hour")
        print("  • Get free NASA API key at: https://api.nasa.gov/")
        print("  • Some services may be rate-limited")

        print("\n🎯 Next Steps:")
        print("  1. Integrate with existing climate models")
        print("  2. Set up real-time monitoring dashboard")
        print("  3. Add automated alerts for fire/weather events")

    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()