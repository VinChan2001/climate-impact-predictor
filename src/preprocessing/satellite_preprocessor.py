"""
Satellite Data Preprocessing Module
Handles cleaning, normalization, and preparation of satellite imagery for analysis
"""

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.enums import Resampling
import xarray as xr
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional, Union
from scipy import ndimage
from skimage import filters, morphology
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SatellitePreprocessor:
    """
    Comprehensive preprocessing pipeline for satellite imagery data
    """

    def __init__(self, input_dir: str = "data/raw", output_dir: str = "data/processed"):
        """Initialize the preprocessor with input and output directories."""
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Preprocessing parameters
        self.cloud_threshold = 0.1
        self.water_threshold = 0.3
        self.vegetation_threshold = 0.2
        self.urban_threshold = 0.1

    def load_time_series_data(self, region: str, index_type: str = "ndvi") -> xr.DataArray:
        """
        Load time series of satellite data for a specific region and index.

        Args:
            region: Region name (e.g., 'amazon')
            index_type: Type of vegetation index ('ndvi', 'ndbi', 'mndwi')

        Returns:
            xarray.DataArray with time series data
        """
        region_dir = self.input_dir / f"{region}_demo"

        if not region_dir.exists():
            raise FileNotFoundError(f"No data found for region {region} at {region_dir}")

        # Find all files for the specified index
        pattern = f"*_{index_type}.tif"
        files = sorted(list(region_dir.glob(pattern)))

        if not files:
            raise FileNotFoundError(f"No {index_type} files found in {region_dir}")

        logger.info(f"Loading {len(files)} {index_type} files for {region}")

        # Load first file to get spatial dimensions
        with rasterio.open(files[0]) as src:
            height, width = src.height, src.width
            transform = src.transform
            crs = src.crs

        # Initialize data array
        dates = []
        data_arrays = []

        for file_path in files:
            # Extract date from filename
            date_str = file_path.stem.split('_')[0]
            try:
                date = pd.to_datetime(date_str)
                dates.append(date)

                # Load raster data
                with rasterio.open(file_path) as src:
                    data = src.read(1)
                    data_arrays.append(data)

            except Exception as e:
                logger.warning(f"Could not process file {file_path}: {e}")
                continue

        # Create xarray DataArray
        data_array = xr.DataArray(
            np.stack(data_arrays),
            dims=['time', 'y', 'x'],
            coords={
                'time': dates,
                'y': np.arange(height),
                'x': np.arange(width)
            },
            attrs={
                'index_type': index_type,
                'region': region,
                'crs': str(crs),
                'transform': transform
            }
        )

        logger.info(f"Loaded {index_type} time series: {data_array.shape}")
        return data_array

    def detect_and_mask_clouds(self, data: xr.DataArray) -> xr.DataArray:
        """
        Detect and mask clouds in satellite imagery.
        Uses simple threshold-based approach for demo data.
        """
        logger.info("Detecting and masking clouds")

        # For NDVI data, clouds typically show up as very low or anomalous values
        cloud_mask = (data < -0.5) | (data > 1.1)

        # Apply morphological operations to refine cloud mask
        for i in range(len(data.time)):
            mask_2d = cloud_mask[i].values
            # Close small holes in cloud mask
            mask_2d = morphology.binary_closing(mask_2d, morphology.disk(3))
            # Remove small cloud patches
            mask_2d = morphology.remove_small_objects(mask_2d, min_size=50)
            cloud_mask[i] = mask_2d

        # Mask cloudy pixels
        cleaned_data = data.where(~cloud_mask, np.nan)

        n_cloudy = cloud_mask.sum().values
        total_pixels = cloud_mask.size
        cloud_percentage = (n_cloudy / total_pixels) * 100

        logger.info(f"Masked {n_cloudy:,} pixels ({cloud_percentage:.2f}%) as clouds")

        return cleaned_data

    def fill_missing_values(self, data: xr.DataArray) -> xr.DataArray:
        """
        Fill missing values using temporal and spatial interpolation.
        """
        logger.info("Filling missing values")

        # First, try temporal interpolation
        data_filled = data.interpolate_na(dim='time', method='linear')

        # For remaining missing values, use spatial interpolation
        for i in range(len(data_filled.time)):
            slice_2d = data_filled[i]
            if slice_2d.isnull().any():
                # Use scipy for spatial interpolation
                values = slice_2d.values
                mask = ~np.isnan(values)

                if mask.sum() > 0:  # If there are valid values
                    # Simple spatial interpolation using nearest neighbor
                    from scipy.ndimage import distance_transform_edt
                    indices = distance_transform_edt(
                        ~mask, return_distances=False, return_indices=True
                    )
                    values[~mask] = values[tuple(indices[:, ~mask])]
                    data_filled[i] = values

        logger.info("Missing value interpolation completed")
        return data_filled

    def smooth_time_series(self, data: xr.DataArray, window_size: int = 3) -> xr.DataArray:
        """
        Apply temporal smoothing to reduce noise in time series.
        """
        logger.info(f"Applying temporal smoothing (window size: {window_size})")

        # Apply rolling mean along time dimension
        smoothed = data.rolling(time=window_size, center=True).mean()

        # Fill edges that can't be smoothed
        smoothed = smoothed.fillna(data)

        return smoothed

    def calculate_time_series_statistics(self, data: xr.DataArray) -> Dict[str, xr.DataArray]:
        """
        Calculate comprehensive time series statistics for each pixel.
        """
        logger.info("Calculating time series statistics")

        stats = {}

        # Basic statistics
        stats['mean'] = data.mean(dim='time')
        stats['std'] = data.std(dim='time')
        stats['min'] = data.min(dim='time')
        stats['max'] = data.max(dim='time')
        stats['range'] = stats['max'] - stats['min']

        # Trend analysis (linear slope)
        time_numeric = data.time.astype('datetime64[D]').astype(float)
        time_centered = time_numeric - time_numeric.mean()

        # Calculate slope for each pixel
        numerator = ((data - data.mean(dim='time')) * time_centered).sum(dim='time')
        denominator = (time_centered ** 2).sum()
        stats['trend'] = numerator / denominator

        # Seasonal analysis
        if len(data.time) >= 12:  # Need at least a year of data
            monthly_data = data.groupby(data.time.dt.month)
            stats['seasonal_amplitude'] = monthly_data.max() - monthly_data.min()
            stats['peak_month'] = monthly_data.mean().argmax(dim='month')

        # Change detection metrics
        stats['total_change'] = data[-1] - data[0]  # First to last
        stats['absolute_change'] = np.abs(data.diff(dim='time')).sum(dim='time')

        # Stability metrics
        stats['coefficient_variation'] = stats['std'] / (stats['mean'] + 1e-8)
        stats['stability'] = 1 / (1 + stats['coefficient_variation'])

        logger.info(f"Calculated {len(stats)} statistical metrics")
        return stats

    def detect_anomalies(self, data: xr.DataArray, threshold: float = 2.5) -> xr.DataArray:
        """
        Detect temporal anomalies in the time series using statistical methods.
        """
        logger.info(f"Detecting anomalies (threshold: {threshold} std)")

        # Calculate rolling statistics
        window_size = min(12, len(data.time) // 3)  # Adaptive window size
        rolling_mean = data.rolling(time=window_size, center=True).mean()
        rolling_std = data.rolling(time=window_size, center=True).std()

        # Fill edges
        rolling_mean = rolling_mean.fillna(data.mean(dim='time'))
        rolling_std = rolling_std.fillna(data.std(dim='time'))

        # Calculate z-scores
        z_scores = np.abs((data - rolling_mean) / (rolling_std + 1e-8))

        # Identify anomalies
        anomalies = z_scores > threshold

        n_anomalies = anomalies.sum().values
        total_observations = anomalies.size
        anomaly_percentage = (n_anomalies / total_observations) * 100

        logger.info(f"Detected {n_anomalies:,} anomalies ({anomaly_percentage:.2f}%)")

        return anomalies

    def create_composite_indices(self, data_dict: Dict[str, xr.DataArray]) -> Dict[str, xr.DataArray]:
        """
        Create composite indices from multiple vegetation indices.
        """
        logger.info("Creating composite indices")

        composites = {}

        if 'ndvi' in data_dict and 'ndbi' in data_dict:
            # Built-up Index (combining vegetation and urban indices)
            composites['built_up_index'] = data_dict['ndbi'] - data_dict['ndvi']

        if 'ndvi' in data_dict and 'mndwi' in data_dict:
            # Enhanced Vegetation Index (combining vegetation and water)
            composites['enhanced_veg'] = data_dict['ndvi'] - 0.5 * data_dict['mndwi']

        if all(k in data_dict for k in ['ndvi', 'ndbi', 'mndwi']):
            # Landscape Heterogeneity Index
            stack = xr.concat([data_dict['ndvi'], data_dict['ndbi'], data_dict['mndwi']], dim='index')
            composites['heterogeneity'] = stack.std(dim='index')

            # Principal component-like combination
            weights = np.array([0.6, 0.3, 0.1])  # Higher weight for vegetation
            composites['landscape_index'] = (
                weights[0] * data_dict['ndvi'] +
                weights[1] * data_dict['ndbi'] +
                weights[2] * data_dict['mndwi']
            )

        logger.info(f"Created {len(composites)} composite indices")
        return composites

    def normalize_data(self, data: xr.DataArray, method: str = "minmax") -> xr.DataArray:
        """
        Normalize data using specified method.
        """
        logger.info(f"Normalizing data using {method} method")

        if method == "minmax":
            min_val = data.min()
            max_val = data.max()
            normalized = (data - min_val) / (max_val - min_val)

        elif method == "zscore":
            mean_val = data.mean()
            std_val = data.std()
            normalized = (data - mean_val) / std_val

        elif method == "robust":
            q25 = data.quantile(0.25)
            q75 = data.quantile(0.75)
            median = data.median()
            iqr = q75 - q25
            normalized = (data - median) / iqr

        else:
            raise ValueError(f"Unknown normalization method: {method}")

        return normalized

    def process_region(self, region: str, indices: List[str] = None) -> Dict[str, Dict]:
        """
        Complete preprocessing pipeline for a region.
        """
        if indices is None:
            indices = ['ndvi', 'ndbi', 'mndwi']

        logger.info(f"Processing region: {region}")
        logger.info(f"Indices to process: {indices}")

        results = {}

        # Load and process each index
        data_dict = {}
        for index in indices:
            try:
                logger.info(f"Processing {index} for {region}")

                # Load time series
                data = self.load_time_series_data(region, index)

                # Preprocessing pipeline
                data = self.detect_and_mask_clouds(data)
                data = self.fill_missing_values(data)
                data = self.smooth_time_series(data)

                # Store processed data
                data_dict[index] = data

                # Calculate statistics
                stats = self.calculate_time_series_statistics(data)

                # Detect anomalies
                anomalies = self.detect_anomalies(data)

                # Store results
                results[index] = {
                    'data': data,
                    'statistics': stats,
                    'anomalies': anomalies,
                    'summary': {
                        'shape': data.shape,
                        'time_range': (str(data.time.min().values), str(data.time.max().values)),
                        'valid_pixels': (~data.isnull()).sum().values,
                        'anomaly_rate': (anomalies.sum() / anomalies.size * 100).values
                    }
                }

                logger.info(f" {index} processing completed")

            except Exception as e:
                logger.error(f" Error processing {index}: {e}")
                continue

        # Create composite indices
        if len(data_dict) > 1:
            composites = self.create_composite_indices(data_dict)
            for comp_name, comp_data in composites.items():
                results[comp_name] = {
                    'data': comp_data,
                    'statistics': self.calculate_time_series_statistics(comp_data),
                    'summary': {
                        'shape': comp_data.shape,
                        'time_range': (str(comp_data.time.min().values), str(comp_data.time.max().values)),
                        'type': 'composite'
                    }
                }

        # Save processed data
        self.save_processed_data(results, region)

        logger.info(f" Region {region} processing completed. Processed {len(results)} indices.")
        return results

    def save_processed_data(self, results: Dict, region: str):
        """Save processed data to disk."""
        output_dir = self.output_dir / region
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving processed data to {output_dir}")

        for index_name, result in results.items():
            # Save the main data array
            data_file = output_dir / f"{index_name}_processed.nc"
            result['data'].to_netcdf(data_file)

            # Save statistics
            stats_file = output_dir / f"{index_name}_statistics.nc"
            stats_dataset = xr.Dataset(result['statistics'])
            stats_dataset.to_netcdf(stats_file)

            # Save summary as CSV
            if 'summary' in result:
                summary_file = output_dir / f"{index_name}_summary.txt"
                with open(summary_file, 'w') as f:
                    for key, value in result['summary'].items():
                        f.write(f"{key}: {value}\n")

        logger.info(f"Data saved to {output_dir}")

def main():
    """Demonstrate the preprocessing pipeline."""
    preprocessor = SatellitePreprocessor()

    print(" Climate Impact Predictor - Data Preprocessing")
    print("=" * 60)

    # Process available regions
    available_regions = ['amazon', 'california', 'bangladesh']

    for region in available_regions:
        try:
            print(f"\n Processing region: {region}")
            results = preprocessor.process_region(region)

            # Display summary
            print(f" Processed {len(results)} indices for {region}")
            for index_name, result in results.items():
                summary = result['summary']
                print(f"   {index_name}: {summary['shape']} | "
                      f"Range: {summary['time_range'][0][:10]} to {summary['time_range'][1][:10]}")

        except FileNotFoundError:
            print(f"  No data found for {region}. Run data collection first.")
        except Exception as e:
            print(f" Error processing {region}: {e}")

    print(f"\n Preprocessing completed! Next steps:")
    print("  1. Run change detection algorithms")
    print("  2. Build predictive models")
    print("  3. Create visualizations")

if __name__ == "__main__":
    main()