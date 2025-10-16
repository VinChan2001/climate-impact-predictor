#!/usr/bin/env python
"""
Real-time Satellite Data Collector using Google Earth Engine
Fetches latest Landsat, Sentinel, and MODIS data for environmental monitoring
"""

import ee
import geemap
import numpy as np
import pandas as pd
import os
from datetime import datetime, timedelta
from pathlib import Path
import logging
import json

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RealtimeSatelliteCollector:
    """Collect real-time satellite data from Google Earth Engine."""

    def __init__(self):
        """Initialize Earth Engine and set up data collections."""
        try:
            # Try to initialize with default project
            try:
                ee.Initialize(project='earthengine-legacy')
            except:
                # Fallback to no project (older approach)
                ee.Initialize()
            logger.info("Google Earth Engine initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Earth Engine: {e}")
            logger.error("Please run: earthengine authenticate")
            raise

        # Define satellite collections
        self.collections = {
            'landsat8': 'LANDSAT/LC08/C02/T1_L2',
            'landsat9': 'LANDSAT/LC09/C02/T1_L2',
            'sentinel2': 'COPERNICUS/S2_SR',
            'modis_ndvi': 'MODIS/061/MOD13Q1',
            'modis_lst': 'MODIS/061/MOD11A1'
        }

        # Define study regions (add your areas of interest)
        self.regions = {
            'amazon': ee.Geometry.Rectangle([-74, -10, -50, 5]),
            'california': ee.Geometry.Rectangle([-125, 32, -114, 42]),
            'congo_basin': ee.Geometry.Rectangle([10, -10, 30, 10]),
            'australia_fires': ee.Geometry.Rectangle([140, -40, 155, -28])
        }

    def get_latest_landsat_data(self, region_name, days_back=30):
        """Get latest Landsat data for a region."""
        if region_name not in self.regions:
            raise ValueError(f"Region {region_name} not found")

        region = self.regions[region_name]
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)

        # Get Landsat 8/9 collection
        landsat = (ee.ImageCollection(self.collections['landsat8'])
                   .merge(ee.ImageCollection(self.collections['landsat9']))
                   .filterDate(start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
                   .filterBounds(region)
                   .filter(ee.Filter.lt('CLOUD_COVER', 20))
                   .sort('system:time_start', False))

        # Get the most recent image
        latest = landsat.first()

        if latest is None:
            logger.warning(f"No recent Landsat data found for {region_name}")
            return None

        # Calculate vegetation indices
        ndvi = latest.normalizedDifference(['SR_B5', 'SR_B4']).rename('ndvi')
        ndbi = latest.normalizedDifference(['SR_B6', 'SR_B5']).rename('ndbi')
        mndwi = latest.normalizedDifference(['SR_B3', 'SR_B6']).rename('mndwi')

        # Combine indices
        indices = ndvi.addBands([ndbi, mndwi])

        # Get image metadata
        image_info = latest.getInfo()
        acquisition_date = datetime.fromtimestamp(image_info['properties']['system:time_start'] / 1000)

        return {
            'image': indices,
            'region': region,
            'acquisition_date': acquisition_date,
            'cloud_cover': image_info['properties']['CLOUD_COVER'],
            'satellite': 'Landsat',
            'scene_id': image_info['properties']['LANDSAT_SCENE_ID']
        }

    def get_latest_sentinel2_data(self, region_name, days_back=10):
        """Get latest Sentinel-2 data for a region."""
        if region_name not in self.regions:
            raise ValueError(f"Region {region_name} not found")

        region = self.regions[region_name]
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)

        # Get Sentinel-2 collection
        sentinel = (ee.ImageCollection(self.collections['sentinel2'])
                   .filterDate(start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
                   .filterBounds(region)
                   .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
                   .sort('system:time_start', False))

        # Get the most recent image
        latest = sentinel.first()

        if latest is None:
            logger.warning(f"No recent Sentinel-2 data found for {region_name}")
            return None

        # Calculate vegetation indices (Sentinel-2 bands)
        ndvi = latest.normalizedDifference(['B8', 'B4']).rename('ndvi')
        ndbi = latest.normalizedDifference(['B11', 'B8']).rename('ndbi')
        mndwi = latest.normalizedDifference(['B3', 'B11']).rename('mndwi')

        # Combine indices
        indices = ndvi.addBands([ndbi, mndwi])

        # Get image metadata
        image_info = latest.getInfo()
        acquisition_date = datetime.fromtimestamp(image_info['properties']['system:time_start'] / 1000)

        return {
            'image': indices,
            'region': region,
            'acquisition_date': acquisition_date,
            'cloud_cover': image_info['properties']['CLOUDY_PIXEL_PERCENTAGE'],
            'satellite': 'Sentinel-2',
            'scene_id': image_info['properties']['PRODUCT_ID']
        }

    def get_latest_modis_data(self, region_name, days_back=16):
        """Get latest MODIS data for a region."""
        if region_name not in self.regions:
            raise ValueError(f"Region {region_name} not found")

        region = self.regions[region_name]
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)

        # Get MODIS NDVI collection
        modis_ndvi = (ee.ImageCollection(self.collections['modis_ndvi'])
                     .filterDate(start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
                     .filterBounds(region)
                     .sort('system:time_start', False))

        # Get MODIS LST collection
        modis_lst = (ee.ImageCollection(self.collections['modis_lst'])
                    .filterDate(start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
                    .filterBounds(region)
                    .sort('system:time_start', False))

        # Get the most recent images
        latest_ndvi = modis_ndvi.first()
        latest_lst = modis_lst.first()

        if latest_ndvi is None:
            logger.warning(f"No recent MODIS data found for {region_name}")
            return None

        # Extract NDVI and LST
        ndvi = latest_ndvi.select('NDVI').multiply(0.0001).rename('ndvi')

        result = {'image': ndvi, 'region': region, 'satellite': 'MODIS'}

        if latest_lst is not None:
            lst = latest_lst.select('LST_Day_1km').multiply(0.02).subtract(273.15).rename('lst')
            result['image'] = result['image'].addBands(lst)

        # Get metadata
        image_info = latest_ndvi.getInfo()
        acquisition_date = datetime.fromtimestamp(image_info['properties']['system:time_start'] / 1000)
        result['acquisition_date'] = acquisition_date

        return result

    def download_data_as_array(self, data_dict, scale=1000, max_pixels=1e8):
        """Download satellite data as numpy arrays."""
        image = data_dict['image']
        region = data_dict['region']

        # Sample the image to get pixel values
        try:
            # Get image as array
            image_array = geemap.ee_to_numpy(
                image,
                region=region,
                scale=scale,
                max_pixels=max_pixels
            )

            return image_array

        except Exception as e:
            logger.error(f"Failed to download data: {e}")
            # Fallback to smaller scale/region if memory issues
            try:
                logger.info("Retrying with smaller scale...")
                image_array = geemap.ee_to_numpy(
                    image,
                    region=region,
                    scale=scale*2,
                    max_pixels=max_pixels/4
                )
                return image_array
            except Exception as e2:
                logger.error(f"Failed again: {e2}")
                return None

    def collect_realtime_data(self, region_name, output_dir="data/realtime"):
        """Collect all available real-time data for a region."""
        logger.info(f"Collecting real-time data for {region_name}")

        # Create output directory
        output_path = Path(output_dir) / region_name
        output_path.mkdir(parents=True, exist_ok=True)

        results = {}

        # Try each data source
        data_sources = [
            ('landsat', self.get_latest_landsat_data),
            ('sentinel2', self.get_latest_sentinel2_data),
            ('modis', self.get_latest_modis_data)
        ]

        for source_name, source_func in data_sources:
            try:
                logger.info(f"Getting {source_name} data...")
                data = source_func(region_name)

                if data is not None:
                    # Download as arrays
                    arrays = self.download_data_as_array(data)

                    if arrays is not None:
                        # Save data
                        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

                        # Save arrays
                        for band_name in ['ndvi', 'ndbi', 'mndwi']:
                            if band_name in arrays:
                                filename = f"{source_name}_{band_name}_{timestamp}.npy"
                                filepath = output_path / filename
                                np.save(filepath, arrays[band_name])
                                logger.info(f"Saved {band_name} data to {filepath}")

                        # Save metadata
                        metadata = {
                            'source': source_name,
                            'satellite': data['satellite'],
                            'acquisition_date': data['acquisition_date'].isoformat(),
                            'region': region_name,
                            'timestamp': timestamp,
                            'cloud_cover': data.get('cloud_cover', 'N/A'),
                            'scene_id': data.get('scene_id', 'N/A')
                        }

                        metadata_file = output_path / f"{source_name}_metadata_{timestamp}.json"
                        with open(metadata_file, 'w') as f:
                            json.dump(metadata, f, indent=2)

                        results[source_name] = {
                            'status': 'success',
                            'data': metadata,
                            'files': [f for f in output_path.glob(f"{source_name}*{timestamp}*")]
                        }
                    else:
                        results[source_name] = {'status': 'download_failed'}
                else:
                    results[source_name] = {'status': 'no_data'}

            except Exception as e:
                logger.error(f"Error collecting {source_name} data: {e}")
                results[source_name] = {'status': 'error', 'message': str(e)}

        # Save collection summary
        summary = {
            'region': region_name,
            'collection_time': datetime.now().isoformat(),
            'results': results
        }

        summary_file = output_path / 'collection_summary.json'
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Real-time data collection completed for {region_name}")
        logger.info(f"Results saved to {output_path}")

        return results

def main():
    """Demo script to collect real-time satellite data."""
    print("🛰️  Real-time Satellite Data Collector")
    print("=" * 50)

    collector = RealtimeSatelliteCollector()

    # Available regions
    regions = list(collector.regions.keys())
    print(f"Available regions: {', '.join(regions)}")

    # Collect data for Amazon region
    region = 'amazon'
    print(f"\n📡 Collecting real-time data for {region}...")

    try:
        results = collector.collect_realtime_data(region)

        print(f"\n✅ Collection Results for {region}:")
        for source, result in results.items():
            status = result['status']
            if status == 'success':
                data = result['data']
                print(f"  {source.upper()}: ✅ Success")
                print(f"    📅 Date: {data['acquisition_date'][:10]}")
                print(f"    🛰️  Satellite: {data['satellite']}")
                if 'cloud_cover' in data and data['cloud_cover'] != 'N/A':
                    print(f"    ☁️  Cloud Cover: {data['cloud_cover']:.1f}%")
            else:
                print(f"  {source.upper()}: ❌ {status}")

        print(f"\n📁 Data saved to: data/realtime/{region}/")
        print("\n🎯 Next Steps:")
        print("  1. Run analysis on the collected data")
        print("  2. Set up automated collection with cron jobs")
        print("  3. Integrate with existing models for real-time predictions")

    except Exception as e:
        print(f"❌ Error: {e}")
        print("Make sure Google Earth Engine is authenticated:")
        print("  earthengine authenticate")

if __name__ == "__main__":
    main()