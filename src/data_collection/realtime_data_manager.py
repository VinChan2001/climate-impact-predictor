#!/usr/bin/env python
"""
Real-time Data Manager
Orchestrates collection from multiple real-time satellite and environmental data sources
"""

import numpy as np
import pandas as pd
import json
from datetime import datetime, timedelta
from pathlib import Path
import logging
import warnings
warnings.filterwarnings('ignore')

# Import our collectors
from nasa_api_collector import NASAAPICollector

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RealtimeDataManager:
    """Manage real-time environmental data collection from multiple sources."""

    def __init__(self, nasa_api_key=None):
        """Initialize all data collectors.

        Args:
            nasa_api_key: NASA API key (optional, uses DEMO_KEY if None)
        """
        self.nasa_collector = NASAAPICollector(nasa_api_key)

        # Try to initialize Earth Engine collector
        self.gee_collector = None
        try:
            from realtime_satellite_collector import RealtimeSatelliteCollector
            self.gee_collector = RealtimeSatelliteCollector()
            logger.info("Google Earth Engine collector initialized")
        except Exception as e:
            logger.warning(f"Google Earth Engine not available: {e}")
            logger.info("Continuing with NASA APIs only")

        # Data sources status
        self.available_sources = {
            'nasa_fires': True,
            'nasa_weather': True,
            'nasa_imagery': True,
            'gee_landsat': self.gee_collector is not None,
            'gee_sentinel': self.gee_collector is not None,
            'gee_modis': self.gee_collector is not None
        }

    def collect_region_data(self, region_name, include_gee=True):
        """Collect comprehensive real-time data for a region.

        Args:
            region_name: Name of region to monitor
            include_gee: Whether to include Google Earth Engine data

        Returns:
            dict: Collection results from all sources
        """
        logger.info(f"Starting comprehensive data collection for {region_name}")

        # Create output directory
        output_dir = Path(f"data/realtime/{region_name}")
        output_dir.mkdir(parents=True, exist_ok=True)

        results = {
            'region': region_name,
            'collection_time': datetime.now().isoformat(),
            'sources': {},
            'summary': {}
        }

        # 1. Collect NASA/Environmental data
        logger.info("Collecting NASA environmental data...")
        try:
            nasa_results = self.nasa_collector.collect_comprehensive_data(region_name)
            results['sources']['nasa'] = {
                'status': 'success',
                'data': nasa_results
            }

            # Extract summary information
            if nasa_results.get('fires'):
                fire_count = nasa_results['fires'].get('fire_count', 0)
                results['summary']['active_fires'] = fire_count

        except Exception as e:
            logger.error(f"NASA data collection failed: {e}")
            results['sources']['nasa'] = {
                'status': 'error',
                'message': str(e)
            }

        # 2. Collect Google Earth Engine data (if available)
        if include_gee and self.gee_collector:
            logger.info("Collecting Google Earth Engine satellite data...")
            try:
                gee_results = self.gee_collector.collect_realtime_data(region_name)
                results['sources']['google_earth_engine'] = {
                    'status': 'success',
                    'data': gee_results
                }

                # Count successful satellite collections
                successful_satellites = sum(1 for r in gee_results.values()
                                          if r.get('status') == 'success')
                results['summary']['satellite_datasets'] = successful_satellites

            except Exception as e:
                logger.error(f"Google Earth Engine collection failed: {e}")
                results['sources']['google_earth_engine'] = {
                    'status': 'error',
                    'message': str(e)
                }

        # 3. Generate unified analysis
        results['summary'].update(self._analyze_collected_data(results))

        # 4. Save comprehensive results
        summary_file = output_dir / 'realtime_collection_summary.json'
        with open(summary_file, 'w') as f:
            json.dump(results, f, indent=2)

        logger.info(f"Real-time data collection completed for {region_name}")
        logger.info(f"Summary saved to: {summary_file}")

        return results

    def _analyze_collected_data(self, results):
        """Analyze the collected data and generate insights."""
        analysis = {
            'data_sources_available': len([s for s in results['sources'].values()
                                         if s.get('status') == 'success']),
            'collection_status': 'complete' if results['sources'] else 'partial',
            'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')
        }

        # Analyze fire activity
        fire_count = results['summary'].get('active_fires', 0)
        if fire_count > 0:
            analysis['fire_alert'] = f"HIGH: {fire_count} active fires detected"
        else:
            analysis['fire_alert'] = "LOW: No active fires detected"

        # Analyze data availability
        successful_sources = [name for name, data in results['sources'].items()
                            if data.get('status') == 'success']
        analysis['available_data_types'] = successful_sources

        return analysis

    def create_monitoring_dashboard_data(self, region_name):
        """Create data formatted for real-time monitoring dashboard."""
        results = self.collect_region_data(region_name)

        # Format for dashboard
        dashboard_data = {
            'region_info': {
                'name': region_name,
                'coordinates': self.nasa_collector.regions.get(region_name, []),
                'last_update': results['collection_time']
            },
            'environmental_status': {
                'fire_count': results['summary'].get('active_fires', 0),
                'fire_risk': 'HIGH' if results['summary'].get('active_fires', 0) > 0 else 'LOW',
                'data_freshness': 'REAL-TIME'
            },
            'data_sources': {
                'nasa_apis': results['sources'].get('nasa', {}).get('status', 'unavailable'),
                'earth_engine': results['sources'].get('google_earth_engine', {}).get('status', 'unavailable'),
                'total_sources': results['summary'].get('data_sources_available', 0)
            },
            'alerts': []
        }

        # Generate alerts
        if results['summary'].get('active_fires', 0) > 0:
            dashboard_data['alerts'].append({
                'type': 'FIRE',
                'severity': 'HIGH',
                'message': f"{results['summary']['active_fires']} active fires detected",
                'timestamp': results['collection_time']
            })

        # Save dashboard data
        dashboard_file = Path(f"data/realtime/{region_name}/dashboard_data.json")
        with open(dashboard_file, 'w') as f:
            json.dump(dashboard_data, f, indent=2)

        return dashboard_data

    def get_available_regions(self):
        """Get list of available regions for monitoring."""
        return list(self.nasa_collector.regions.keys())

    def get_data_source_status(self):
        """Get status of all data sources."""
        return self.available_sources

def main():
    """Demo real-time data management."""
    print("🌍 Real-time Environmental Data Manager")
    print("=" * 50)

    # Initialize manager
    manager = RealtimeDataManager()

    # Show available regions
    regions = manager.get_available_regions()
    print(f"Available regions: {', '.join(regions)}")

    # Show data source status
    sources = manager.get_data_source_status()
    print(f"\n📡 Data Sources Status:")
    for source, available in sources.items():
        status = "✅ Available" if available else "❌ Unavailable"
        print(f"  {source}: {status}")

    # Collect data for Amazon region
    region = 'amazon'
    print(f"\n🔄 Collecting real-time data for {region}...")

    try:
        # Collect comprehensive data
        results = manager.collect_region_data(region, include_gee=False)  # Skip GEE for demo

        print(f"\n📊 Collection Summary:")
        summary = results['summary']
        print(f"  🔥 Active Fires: {summary.get('active_fires', 0)}")
        print(f"  📡 Data Sources: {summary.get('data_sources_available', 0)}")
        print(f"  🎯 Status: {summary.get('collection_status', 'unknown')}")

        # Create dashboard data
        dashboard_data = manager.create_monitoring_dashboard_data(region)
        print(f"\n📈 Dashboard Data Created:")
        print(f"  🚨 Fire Risk: {dashboard_data['environmental_status']['fire_risk']}")
        print(f"  📊 Active Sources: {dashboard_data['data_sources']['total_sources']}")
        print(f"  ⚠️  Alerts: {len(dashboard_data['alerts'])}")

        print(f"\n📁 All data saved to: data/realtime/{region}/")
        print("\n🎯 Real-time Monitoring Capabilities:")
        print("  ✅ Fire detection and alerts")
        print("  ✅ Weather monitoring")
        print("  ✅ Multi-source data integration")
        print("  ✅ Dashboard-ready data format")
        print("  ✅ Automated collection pipeline")

    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()