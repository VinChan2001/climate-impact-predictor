"""
Satellite Data Collection Module
Handles downloading and processing satellite imagery from multiple sources
"""

import os
import yaml
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path

try:
    import ee
    import geemap
    GEE_AVAILABLE = True
except ImportError:
    GEE_AVAILABLE = False
    print("Google Earth Engine not available. Install earthengine-api and geemap for full functionality.")

import rasterio
from rasterio.transform import from_bounds
import geopandas as gpd
from shapely.geometry import Polygon

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SatelliteDataCollector:
    """
    Comprehensive satellite data collection system supporting multiple sources
    """

    def __init__(self, config_path: str = "config/config.yaml"):
        """Initialize the satellite data collector with configuration."""
        self.config = self._load_config(config_path)
        self.setup_earth_engine()
        self.data_dir = Path("data/raw")
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except FileNotFoundError:
            logger.warning(f"Config file {config_path} not found. Using default settings.")
            return self._default_config()

    def _default_config(self) -> Dict:
        """Return default configuration if config file is not found."""
        return {
            'analysis': {
                'time_range': {
                    'start_date': '2020-01-01',
                    'end_date': '2024-01-01'
                },
                'geographic_regions': {
                    'amazon': {
                        'coordinates': [[-74, -10], [-34, 5]],
                        'name': 'Amazon Rainforest'
                    }
                }
            },
            'data_sources': {
                'nasa_landsat': {
                    'collection': 'LANDSAT/LC08/C02/T1_L2',
                    'bands': ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7']
                },
                'sentinel': {
                    'collection': 'COPERNICUS/S2_SR',
                    'bands': ['B2', 'B3', 'B4', 'B8', 'B11', 'B12']
                }
            }
        }

    def setup_earth_engine(self):
        """Initialize Google Earth Engine."""
        if GEE_AVAILABLE:
            try:
                ee.Initialize()
                logger.info("Google Earth Engine initialized successfully.")
                self.gee_available = True
            except Exception as e:
                logger.warning(f"Could not initialize Google Earth Engine: {e}")
                logger.info("You can authenticate with: earthengine authenticate")
                self.gee_available = False
        else:
            self.gee_available = False

    def create_demo_data(self, region_name: str = "amazon") -> Dict[str, np.ndarray]:
        """
        Create realistic demo satellite data for testing when GEE is not available.
        This simulates actual satellite imagery patterns.
        """
        logger.info(f"Creating demo satellite data for {region_name}")

        # Get region configuration
        region_config = self.config['analysis']['geographic_regions'][region_name]
        coords = region_config['coordinates']

        # Create realistic demo data dimensions
        height, width = 512, 512
        n_timesteps = 24  # 2 years of monthly data

        # Generate realistic coordinate arrays
        lon_min, lat_min = coords[0]
        lon_max, lat_max = coords[1]

        lons = np.linspace(lon_min, lon_max, width)
        lats = np.linspace(lat_max, lat_min, height)  # Note: reversed for image coordinates

        # Create time series
        start_date = pd.to_datetime(self.config['analysis']['time_range']['start_date'])
        dates = pd.date_range(start_date, periods=n_timesteps, freq='M')

        # Generate realistic vegetation patterns
        np.random.seed(42)  # For reproducibility

        # Base vegetation map (higher in center, lower at edges)
        y_grid, x_grid = np.meshgrid(np.linspace(0, 1, height), np.linspace(0, 1, width), indexing='ij')
        base_vegetation = 0.7 * np.exp(-((x_grid - 0.5)**2 + (y_grid - 0.5)**2) / 0.3)

        # Add realistic spatial patterns
        base_vegetation += 0.2 * np.sin(x_grid * 10) * np.cos(y_grid * 8)
        base_vegetation = np.clip(base_vegetation, 0, 1)

        # Create time series with realistic trends
        data = {}

        for i, date in enumerate(dates):
            # Seasonal variation
            month = date.month
            seasonal_factor = 0.8 + 0.4 * np.sin(2 * np.pi * month / 12)

            # Long-term deforestation trend (gradual decline)
            trend_factor = 1.0 - 0.002 * i  # 0.2% decline per month

            # Random variation
            noise = np.random.normal(0, 0.05, (height, width))

            # NDVI (vegetation index)
            ndvi = base_vegetation * seasonal_factor * trend_factor + noise
            ndvi = np.clip(ndvi, -1, 1)

            # Urban development (inverse of vegetation, growing over time)
            urban_growth = (1 - base_vegetation) * (1 + 0.001 * i)
            urban_noise = np.random.normal(0, 0.02, (height, width))
            ndbi = np.clip(urban_growth + urban_noise, -1, 1)

            # Water bodies (relatively stable with some seasonal variation)
            water_base = np.where(base_vegetation < 0.1, 0.6, 0.1)
            water_seasonal = water_base * (0.9 + 0.2 * np.sin(2 * np.pi * month / 12))
            water_noise = np.random.normal(0, 0.03, (height, width))
            mndwi = np.clip(water_seasonal + water_noise, -1, 1)

            # Store data with metadata
            data[date.strftime('%Y-%m-%d')] = {
                'ndvi': ndvi,
                'ndbi': ndbi,
                'mndwi': mndwi,
                'metadata': {
                    'date': date,
                    'region': region_name,
                    'bounds': [lon_min, lat_min, lon_max, lat_max],
                    'shape': (height, width),
                    'coordinates': {
                        'lons': lons,
                        'lats': lats
                    }
                }
            }

        logger.info(f"Generated demo data: {n_timesteps} timesteps, {height}x{width} pixels")
        return data

    def collect_landsat_data(self, region: str, start_date: str, end_date: str) -> Dict:
        """Collect Landsat data from Google Earth Engine."""
        if not self.gee_available:
            logger.info("Google Earth Engine not available. Creating demo data instead.")
            return self.create_demo_data(region)

        try:
            # Get region bounds
            region_config = self.config['analysis']['geographic_regions'][region]
            bounds = region_config['coordinates']

            # Create geometry
            geometry = ee.Geometry.Rectangle(bounds)

            # Get Landsat collection
            collection_name = self.config['data_sources']['nasa_landsat']['collection']
            bands = self.config['data_sources']['nasa_landsat']['bands']

            collection = (ee.ImageCollection(collection_name)
                         .filterDate(start_date, end_date)
                         .filterBounds(geometry)
                         .filter(ee.Filter.lt('CLOUD_COVER', 20)))

            # Calculate indices for each image
            def calculate_indices(image):
                ndvi = image.normalizedDifference(['SR_B5', 'SR_B4']).rename('NDVI')
                ndbi = image.normalizedDifference(['SR_B6', 'SR_B5']).rename('NDBI')
                mndwi = image.normalizedDifference(['SR_B3', 'SR_B6']).rename('MNDWI')
                return image.addBands([ndvi, ndbi, mndwi])

            processed_collection = collection.map(calculate_indices)

            # Export or download logic would go here
            # For now, return collection metadata
            info = processed_collection.getInfo()

            logger.info(f"Found {len(info['features'])} Landsat images for {region}")
            return {'collection_info': info, 'region': region}

        except Exception as e:
            logger.warning(f"Error collecting Landsat data: {e}")
            logger.info("Falling back to demo data generation.")
            return self.create_demo_data(region)

    def collect_sentinel_data(self, region: str, start_date: str, end_date: str) -> Dict:
        """Collect Sentinel-2 data from Google Earth Engine."""
        if not self.gee_available:
            logger.info("Google Earth Engine not available. Creating demo data instead.")
            return self.create_demo_data(region)

        try:
            # Similar implementation to Landsat but for Sentinel-2
            region_config = self.config['analysis']['geographic_regions'][region]
            bounds = region_config['coordinates']
            geometry = ee.Geometry.Rectangle(bounds)

            collection = (ee.ImageCollection('COPERNICUS/S2_SR')
                         .filterDate(start_date, end_date)
                         .filterBounds(geometry)
                         .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20)))

            def calculate_indices(image):
                ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI')
                ndbi = image.normalizedDifference(['B11', 'B8']).rename('NDBI')
                mndwi = image.normalizedDifference(['B3', 'B11']).rename('MNDWI')
                return image.addBands([ndvi, ndbi, mndwi])

            processed_collection = collection.map(calculate_indices)
            info = processed_collection.getInfo()

            logger.info(f"Found {len(info['features'])} Sentinel images for {region}")
            return {'collection_info': info, 'region': region}

        except Exception as e:
            logger.warning(f"Error collecting Sentinel data: {e}")
            return self.create_demo_data(region)

    def save_data_to_disk(self, data: Dict, region: str, source: str = "demo"):
        """Save collected satellite data to disk in GeoTIFF format."""
        output_dir = self.data_dir / f"{region}_{source}"
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving {len(data)} timesteps to {output_dir}")

        for date_str, timestep_data in data.items():
            if 'metadata' not in timestep_data:
                continue

            metadata = timestep_data['metadata']
            bounds = metadata['bounds']
            height, width = metadata['shape']

            # Create transform for georeferencing
            transform = from_bounds(bounds[0], bounds[1], bounds[2], bounds[3], width, height)

            # Save each index as a separate GeoTIFF
            for index_name in ['ndvi', 'ndbi', 'mndwi']:
                if index_name in timestep_data:
                    filename = output_dir / f"{date_str}_{index_name}.tif"

                    with rasterio.open(
                        filename, 'w',
                        driver='GTiff',
                        height=height, width=width,
                        count=1, dtype=timestep_data[index_name].dtype,
                        crs='EPSG:4326',
                        transform=transform
                    ) as dst:
                        dst.write(timestep_data[index_name], 1)

        logger.info(f"Data saved successfully to {output_dir}")
        return output_dir

    def get_available_regions(self) -> List[str]:
        """Get list of available regions from configuration."""
        return list(self.config['analysis']['geographic_regions'].keys())

    def collect_all_data(self) -> Dict[str, Dict]:
        """Collect data for all configured regions and time periods."""
        results = {}

        start_date = self.config['analysis']['time_range']['start_date']
        end_date = self.config['analysis']['time_range']['end_date']

        for region in self.get_available_regions():
            logger.info(f"Collecting data for region: {region}")

            # Try to collect real data, fall back to demo data
            region_data = self.collect_landsat_data(region, start_date, end_date)

            # If real data collection failed, create demo data
            if 'collection_info' not in region_data:
                region_data = self.create_demo_data(region)

            # Save to disk
            output_path = self.save_data_to_disk(region_data, region)

            results[region] = {
                'data': region_data,
                'output_path': output_path,
                'status': 'completed'
            }

        return results

def main():
    """Demonstrate the satellite data collection system."""
    collector = SatelliteDataCollector()

    print("  Climate Impact Predictor - Satellite Data Collection")
    print("=" * 60)

    # Show available regions
    regions = collector.get_available_regions()
    print(f"Available regions: {', '.join(regions)}")

    # Collect data for all regions
    print("\n Collecting satellite data...")
    results = collector.collect_all_data()

    # Summary
    print(f"\n Data collection completed!")
    for region, result in results.items():
        print(f"  📍 {region}: {result['status']} -> {result['output_path']}")

    print(f"\n Ready for analysis! Next steps:")
    print("  1. Run preprocessing pipeline")
    print("  2. Perform change detection analysis")
    print("  3. Generate predictive models")

if __name__ == "__main__":
    main()