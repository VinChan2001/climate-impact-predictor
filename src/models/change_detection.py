"""
Change Detection Algorithms for Environmental Monitoring
Implements various algorithms to detect environmental changes from satellite time series
"""

import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional, Union
from scipy import stats, signal
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ChangePoint:
    """Represents a detected change point in the time series."""
    timestamp: pd.Timestamp
    magnitude: float
    confidence: float
    change_type: str
    affected_area: float

@dataclass
class ChangeDetectionResults:
    """Container for change detection results."""
    change_points: List[ChangePoint]
    trend_map: xr.DataArray
    change_magnitude_map: xr.DataArray
    change_probability_map: xr.DataArray
    summary_statistics: Dict

class ChangeDetector:
    """
    Comprehensive change detection system for environmental monitoring.
    """

    def __init__(self, min_change_magnitude: float = 0.1, confidence_threshold: float = 0.8):
        """
        Initialize the change detector.

        Args:
            min_change_magnitude: Minimum magnitude to consider as significant change
            confidence_threshold: Minimum confidence level for change detection
        """
        self.min_change_magnitude = min_change_magnitude
        self.confidence_threshold = confidence_threshold

    def cusum_change_detection(self, data: xr.DataArray, threshold: float = None) -> xr.DataArray:
        """
        CUSUM (Cumulative Sum) change detection algorithm.
        Detects shifts in the mean of the time series.
        """
        logger.info("Running CUSUM change detection")

        if threshold is None:
            threshold = 2 * data.std(dim='time').mean().values

        # Calculate cumulative sum of deviations from mean
        mean_val = data.mean(dim='time')
        deviations = data - mean_val

        # Forward CUSUM
        cusum_pos = xr.zeros_like(data)
        cusum_neg = xr.zeros_like(data)

        for i in range(1, len(data.time)):
            cusum_pos[i] = np.maximum(0, cusum_pos[i-1] + deviations[i])
            cusum_neg[i] = np.minimum(0, cusum_neg[i-1] + deviations[i])

        # Detect change points where CUSUM exceeds threshold
        change_mask = (np.abs(cusum_pos) > threshold) | (np.abs(cusum_neg) > threshold)

        return change_mask

    def breakpoint_detection(self, data: xr.DataArray, min_segment_length: int = 6) -> Dict:
        """
        Detect structural breakpoints in time series using Pettitt's test.
        """
        logger.info("Running breakpoint detection")

        def pettitt_test(x):
            """Pettitt's test for change point detection."""
            n = len(x)
            if n < 2 * min_segment_length:
                return 0, 0, 1.0  # No change point, low significance

            # Calculate U statistics
            U = np.zeros(n)
            for t in range(n):
                U[t] = sum(np.sign(x[t] - x[j]) for j in range(n))

            # Calculate cumulative sum
            S = np.cumsum(U)

            # Find maximum absolute value and its position
            Kt = np.argmax(np.abs(S[min_segment_length:-min_segment_length])) + min_segment_length
            Kt_value = abs(S[Kt])

            # Calculate p-value approximation
            p_value = 2 * np.exp(-6 * (Kt_value**2) / (n**3 + n**2))

            return Kt, Kt_value, p_value

        # Apply Pettitt's test to each pixel
        breakpoints = np.zeros(data.shape[1:])
        p_values = np.zeros(data.shape[1:])
        change_magnitudes = np.zeros(data.shape[1:])

        for i in range(data.shape[1]):
            for j in range(data.shape[2]):
                pixel_series = data[:, i, j].values
                if not np.isnan(pixel_series).all():
                    bp, magnitude, p_val = pettitt_test(pixel_series)
                    breakpoints[i, j] = bp
                    p_values[i, j] = p_val
                    if bp > 0 and bp < len(pixel_series):
                        change_magnitudes[i, j] = abs(
                            np.mean(pixel_series[bp:]) - np.mean(pixel_series[:bp])
                        )

        # Convert to xarray
        coords = {'y': data.y, 'x': data.x}
        breakpoint_map = xr.DataArray(breakpoints, coords=coords, dims=['y', 'x'])
        p_value_map = xr.DataArray(p_values, coords=coords, dims=['y', 'x'])
        magnitude_map = xr.DataArray(change_magnitudes, coords=coords, dims=['y', 'x'])

        return {
            'breakpoint_map': breakpoint_map,
            'p_value_map': p_value_map,
            'magnitude_map': magnitude_map,
            'significant_changes': p_value_map < 0.05
        }

    def trend_analysis(self, data: xr.DataArray) -> Dict[str, xr.DataArray]:
        """
        Comprehensive trend analysis using multiple methods.
        """
        logger.info("Running trend analysis")

        # Convert time to numeric for regression
        time_numeric = data.time.astype('datetime64[D]').astype(float)
        time_centered = time_numeric - time_numeric.mean()

        results = {}

        # 1. Linear trend (slope)
        numerator = ((data - data.mean(dim='time')) * time_centered).sum(dim='time')
        denominator = (time_centered ** 2).sum()
        slope = numerator / denominator
        results['linear_trend'] = slope

        # 2. Mann-Kendall trend test
        def mann_kendall_pixel(x):
            """Mann-Kendall test for a single pixel time series."""
            n = len(x)
            if np.isnan(x).all() or n < 3:
                return 0, 1  # No trend, p-value = 1

            # Calculate S statistic
            S = 0
            for i in range(n-1):
                for j in range(i+1, n):
                    if not (np.isnan(x[i]) or np.isnan(x[j])):
                        S += np.sign(x[j] - x[i])

            # Calculate variance
            n_valid = n - np.isnan(x).sum()
            var_S = n_valid * (n_valid - 1) * (2 * n_valid + 5) / 18

            if var_S == 0:
                return 0, 1

            # Calculate Z statistic
            if S > 0:
                Z = (S - 1) / np.sqrt(var_S)
            elif S < 0:
                Z = (S + 1) / np.sqrt(var_S)
            else:
                Z = 0

            # Two-tailed p-value
            p_value = 2 * (1 - stats.norm.cdf(abs(Z)))

            return Z, p_value

        # Apply Mann-Kendall test to each pixel
        mk_z = np.zeros(data.shape[1:])
        mk_p = np.zeros(data.shape[1:])

        for i in range(data.shape[1]):
            for j in range(data.shape[2]):
                pixel_series = data[:, i, j].values
                z_val, p_val = mann_kendall_pixel(pixel_series)
                mk_z[i, j] = z_val
                mk_p[i, j] = p_val

        coords = {'y': data.y, 'x': data.x}
        results['mann_kendall_z'] = xr.DataArray(mk_z, coords=coords, dims=['y', 'x'])
        results['mann_kendall_p'] = xr.DataArray(mk_p, coords=coords, dims=['y', 'x'])
        results['significant_trend'] = results['mann_kendall_p'] < 0.05

        # 3. Seasonal trend decomposition
        if len(data.time) >= 24:  # Need at least 2 years for seasonal analysis
            # Group by month and calculate seasonal component
            monthly_means = data.groupby(data.time.dt.month).mean(dim='time')
            seasonal_amplitude = monthly_means.max(dim='month') - monthly_means.min(dim='month')
            results['seasonal_amplitude'] = seasonal_amplitude

            # Calculate deseasonalized trend
            seasonal_cycle = data.groupby(data.time.dt.month) - monthly_means
            deseasonalized = data - seasonal_cycle

            # Recalculate trend on deseasonalized data
            numerator_ds = ((deseasonalized - deseasonalized.mean(dim='time')) * time_centered).sum(dim='time')
            results['deseasonalized_trend'] = numerator_ds / denominator

        # 4. Change rate analysis
        # Calculate rate of change (first derivative)
        change_rate = data.diff(dim='time')
        results['mean_change_rate'] = change_rate.mean(dim='time')
        results['change_rate_std'] = change_rate.std(dim='time')

        # 5. Acceleration (second derivative)
        acceleration = change_rate.diff(dim='time')
        results['mean_acceleration'] = acceleration.mean(dim='time')

        return results

    def anomaly_detection(self, data: xr.DataArray) -> Dict[str, xr.DataArray]:
        """
        Detect anomalies in time series using multiple methods.
        """
        logger.info("Running anomaly detection")

        results = {}

        # 1. Statistical anomalies (Z-score based)
        mean_val = data.mean(dim='time')
        std_val = data.std(dim='time')
        z_scores = abs((data - mean_val) / std_val)

        results['statistical_anomalies'] = z_scores > 3
        results['anomaly_intensity'] = z_scores.max(dim='time')

        # 2. Isolation Forest for multivariate anomalies
        # Reshape data for sklearn
        n_time, n_y, n_x = data.shape
        data_reshaped = data.values.reshape(n_time, -1).T  # (pixels, time)

        # Remove pixels with too many NaN values
        valid_mask = (~np.isnan(data_reshaped)).sum(axis=1) > (n_time * 0.7)
        valid_data = data_reshaped[valid_mask]

        if len(valid_data) > 100:  # Need sufficient data for Isolation Forest
            # Impute remaining NaN values
            for i in range(len(valid_data)):
                series = valid_data[i]
                if np.isnan(series).any():
                    valid_data[i] = pd.Series(series).interpolate().fillna(method='bfill').fillna(method='ffill').values

            # Apply Isolation Forest
            iso_forest = IsolationForest(contamination=0.1, random_state=42)
            anomaly_labels = iso_forest.fit_predict(valid_data)
            anomaly_scores = iso_forest.score_samples(valid_data)

            # Map back to spatial grid
            anomaly_map = np.zeros(n_y * n_x)
            score_map = np.zeros(n_y * n_x)

            anomaly_map[valid_mask] = (anomaly_labels == -1).astype(float)
            score_map[valid_mask] = -anomaly_scores  # Convert to positive values

            results['spatial_anomalies'] = xr.DataArray(
                anomaly_map.reshape(n_y, n_x),
                coords={'y': data.y, 'x': data.x},
                dims=['y', 'x']
            )
            results['anomaly_scores'] = xr.DataArray(
                score_map.reshape(n_y, n_x),
                coords={'y': data.y, 'x': data.x},
                dims=['y', 'x']
            )

        # 3. Temporal clustering for pattern-based anomalies
        if len(data.time) >= 12:
            # Use time series shape clustering
            valid_series = []
            valid_indices = []

            for i in range(n_y):
                for j in range(n_x):
                    series = data[:, i, j].values
                    if (~np.isnan(series)).sum() > (len(series) * 0.7):
                        # Interpolate and normalize
                        series_clean = pd.Series(series).interpolate().fillna(method='bfill').fillna(method='ffill').values
                        series_norm = (series_clean - np.mean(series_clean)) / (np.std(series_clean) + 1e-8)
                        valid_series.append(series_norm)
                        valid_indices.append((i, j))

            if len(valid_series) > 50:
                # Cluster time series patterns
                kmeans = KMeans(n_clusters=min(5, len(valid_series)//10), random_state=42)
                cluster_labels = kmeans.fit_predict(valid_series)

                # Identify anomalous clusters (small clusters)
                cluster_counts = pd.Series(cluster_labels).value_counts()
                anomalous_clusters = cluster_counts[cluster_counts < cluster_counts.quantile(0.2)].index

                # Map back to grid
                pattern_anomaly_map = np.zeros((n_y, n_x))
                for idx, (i, j) in enumerate(valid_indices):
                    if cluster_labels[idx] in anomalous_clusters:
                        pattern_anomaly_map[i, j] = 1

                results['pattern_anomalies'] = xr.DataArray(
                    pattern_anomaly_map,
                    coords={'y': data.y, 'x': data.x},
                    dims=['y', 'x']
                )

        return results

    def forest_change_detection(self, ndvi_data: xr.DataArray) -> Dict[str, xr.DataArray]:
        """
        Specialized forest change detection using NDVI time series.
        """
        logger.info("Running forest change detection")

        results = {}

        # 1. Forest loss detection
        # Define forest areas (high NDVI values)
        forest_threshold = 0.6
        initial_forest = ndvi_data[0] > forest_threshold
        final_forest = ndvi_data[-1] > forest_threshold

        # Forest loss
        forest_loss = initial_forest & (~final_forest)
        results['forest_loss'] = forest_loss

        # 2. Deforestation rate calculation
        # Calculate NDVI decline rate in forested areas
        trend_results = self.trend_analysis(ndvi_data)
        forest_decline = (trend_results['linear_trend'] < -0.001) & initial_forest
        results['deforestation_areas'] = forest_decline

        # 3. Forest degradation (gradual decline)
        # Areas with significant negative trend but still above forest threshold
        forest_degradation = (
            (trend_results['linear_trend'] < -0.0005) &
            (ndvi_data[-1] > forest_threshold * 0.8) &
            initial_forest
        )
        results['forest_degradation'] = forest_degradation

        # 4. Recovery areas (reforestation)
        non_forest_initial = ndvi_data[0] < forest_threshold
        forest_final = ndvi_data[-1] > forest_threshold
        forest_recovery = non_forest_initial & forest_final
        results['forest_recovery'] = forest_recovery

        # 5. Calculate areas
        pixel_area = 30 * 30  # Assuming 30m resolution (Landsat)
        results['forest_loss_area_ha'] = forest_loss.sum() * pixel_area / 10000
        results['degradation_area_ha'] = forest_degradation.sum() * pixel_area / 10000
        results['recovery_area_ha'] = forest_recovery.sum() * pixel_area / 10000

        return results

    def urban_expansion_detection(self, ndbi_data: xr.DataArray, ndvi_data: xr.DataArray) -> Dict[str, xr.DataArray]:
        """
        Detect urban expansion using NDBI and NDVI indices.
        """
        logger.info("Running urban expansion detection")

        results = {}

        # 1. Urban area definition
        urban_threshold_ndbi = 0.1
        urban_threshold_ndvi = 0.3

        initial_urban = (ndbi_data[0] > urban_threshold_ndbi) & (ndvi_data[0] < urban_threshold_ndvi)
        final_urban = (ndbi_data[-1] > urban_threshold_ndbi) & (ndvi_data[-1] < urban_threshold_ndvi)

        # 2. Urban expansion
        urban_expansion = final_urban & (~initial_urban)
        results['urban_expansion'] = urban_expansion

        # 3. Urban intensification (increased building density)
        ndbi_increase = ndbi_data[-1] - ndbi_data[0]
        urban_intensification = (ndbi_increase > 0.05) & initial_urban
        results['urban_intensification'] = urban_intensification

        # 4. Calculate expansion rate
        trend_results = self.trend_analysis(ndbi_data)
        rapid_urban_growth = (trend_results['linear_trend'] > 0.001) & (~initial_urban)
        results['rapid_urban_growth'] = rapid_urban_growth

        # 5. Calculate areas
        pixel_area = 30 * 30  # Assuming 30m resolution
        results['expansion_area_ha'] = urban_expansion.sum() * pixel_area / 10000
        results['intensification_area_ha'] = urban_intensification.sum() * pixel_area / 10000

        return results

    def detect_all_changes(self, data_dict: Dict[str, xr.DataArray], region: str) -> ChangeDetectionResults:
        """
        Comprehensive change detection analysis combining all methods.
        """
        logger.info(f"Running comprehensive change detection for {region}")

        all_results = {}

        # Run analysis for each index
        for index_name, data in data_dict.items():
            logger.info(f"Analyzing {index_name}")

            index_results = {}

            # Basic change detection
            index_results['cusum'] = self.cusum_change_detection(data)
            index_results['breakpoints'] = self.breakpoint_detection(data)
            index_results['trends'] = self.trend_analysis(data)
            index_results['anomalies'] = self.anomaly_detection(data)

            all_results[index_name] = index_results

        # Specialized analyses
        if 'ndvi' in data_dict:
            all_results['forest_changes'] = self.forest_change_detection(data_dict['ndvi'])

        if 'ndbi' in data_dict and 'ndvi' in data_dict:
            all_results['urban_changes'] = self.urban_expansion_detection(
                data_dict['ndbi'], data_dict['ndvi']
            )

        # Create summary change maps
        summary_results = self._create_summary_maps(all_results, data_dict)

        # Generate change points
        change_points = self._extract_change_points(all_results, data_dict)

        # Calculate summary statistics
        summary_stats = self._calculate_summary_statistics(all_results, region)

        return ChangeDetectionResults(
            change_points=change_points,
            trend_map=summary_results.get('overall_trend'),
            change_magnitude_map=summary_results.get('change_magnitude'),
            change_probability_map=summary_results.get('change_probability'),
            summary_statistics=summary_stats
        )

    def _create_summary_maps(self, results: Dict, data_dict: Dict) -> Dict[str, xr.DataArray]:
        """Create summary maps combining all change detection results."""

        summary = {}

        # Get spatial coordinates from first dataset
        first_data = list(data_dict.values())[0]
        coords = {'y': first_data.y, 'x': first_data.x}

        # Overall trend map (combine NDVI and NDBI trends)
        if 'ndvi' in results and 'trends' in results['ndvi']:
            ndvi_trend = results['ndvi']['trends']['linear_trend']
            overall_trend = ndvi_trend.copy()

            if 'ndbi' in results and 'trends' in results['ndbi']:
                ndbi_trend = results['ndbi']['trends']['linear_trend']
                # Combine trends: negative NDVI trend OR positive NDBI trend indicates degradation
                overall_trend = np.where(
                    (ndvi_trend < -0.001) | (ndbi_trend > 0.001),
                    -1,  # Degradation
                    np.where(
                        (ndvi_trend > 0.001) & (ndbi_trend < -0.001),
                        1,   # Improvement
                        0    # Stable
                    )
                )
                overall_trend = xr.DataArray(overall_trend, coords=coords, dims=['y', 'x'])

            summary['overall_trend'] = overall_trend

        # Change magnitude map
        change_magnitudes = []
        for index_name, index_results in results.items():
            if isinstance(index_results, dict) and 'breakpoints' in index_results:
                mag = index_results['breakpoints']['magnitude_map']
                change_magnitudes.append(mag)

        if change_magnitudes:
            summary['change_magnitude'] = xr.concat(change_magnitudes, dim='index').max(dim='index')

        # Change probability map (based on multiple detection methods)
        probability_maps = []
        for index_name, index_results in results.items():
            if isinstance(index_results, dict):
                prob_components = []

                if 'breakpoints' in index_results:
                    significant = index_results['breakpoints']['significant_changes']
                    prob_components.append(significant.astype(float))

                if 'trends' in index_results:
                    significant_trend = index_results['trends']['significant_trend']
                    prob_components.append(significant_trend.astype(float))

                if prob_components:
                    index_prob = xr.concat(prob_components, dim='method').mean(dim='method')
                    probability_maps.append(index_prob)

        if probability_maps:
            summary['change_probability'] = xr.concat(probability_maps, dim='index').mean(dim='index')

        return summary

    def _extract_change_points(self, results: Dict, data_dict: Dict) -> List[ChangePoint]:
        """Extract significant change points from analysis results."""

        change_points = []

        # Get time coordinates
        first_data = list(data_dict.values())[0]
        times = first_data.time

        for index_name, index_results in results.items():
            if isinstance(index_results, dict) and 'breakpoints' in index_results:
                breakpoint_map = index_results['breakpoints']['breakpoint_map']
                magnitude_map = index_results['breakpoints']['magnitude_map']
                p_value_map = index_results['breakpoints']['p_value_map']

                # Find significant breakpoints
                significant_mask = (p_value_map < 0.05) & (magnitude_map > self.min_change_magnitude)

                if significant_mask.any():
                    # Get coordinates of significant changes
                    y_coords, x_coords = np.where(significant_mask.values)

                    for y_idx, x_idx in zip(y_coords, x_coords):
                        bp_time_idx = int(breakpoint_map[y_idx, x_idx].values)
                        if 0 < bp_time_idx < len(times):
                            change_time = times[bp_time_idx]
                            magnitude = magnitude_map[y_idx, x_idx].values
                            confidence = 1 - p_value_map[y_idx, x_idx].values

                            change_points.append(ChangePoint(
                                timestamp=pd.to_datetime(change_time.values),
                                magnitude=float(magnitude),
                                confidence=float(confidence),
                                change_type=f"{index_name}_breakpoint",
                                affected_area=1.0  # Single pixel for now
                            ))

        # Sort by confidence and return top changes
        change_points.sort(key=lambda x: x.confidence, reverse=True)
        return change_points[:20]  # Return top 20 most confident changes

    def _calculate_summary_statistics(self, results: Dict, region: str) -> Dict:
        """Calculate summary statistics for the change detection analysis."""

        stats = {
            'region': region,
            'analysis_date': pd.Timestamp.now(),
            'indices_analyzed': [],
            'change_metrics': {}
        }

        for index_name, index_results in results.items():
            if isinstance(index_results, dict):
                stats['indices_analyzed'].append(index_name)

                # Count significant changes
                if 'breakpoints' in index_results:
                    significant_changes = index_results['breakpoints']['significant_changes']
                    stats['change_metrics'][f'{index_name}_significant_changes'] = int(significant_changes.sum().values)

                if 'trends' in index_results:
                    significant_trends = index_results['trends']['significant_trend']
                    stats['change_metrics'][f'{index_name}_significant_trends'] = int(significant_trends.sum().values)

            elif isinstance(index_results, xr.DataArray):
                # Handle specialized change results
                if 'forest_loss' in str(index_name):
                    stats['change_metrics']['forest_loss_pixels'] = int(index_results.sum().values)
                elif 'urban_expansion' in str(index_name):
                    stats['change_metrics']['urban_expansion_pixels'] = int(index_results.sum().values)

        return stats

def main():
    """Demonstrate the change detection system."""
    from src.preprocessing.satellite_preprocessor import SatellitePreprocessor

    print(" Climate Impact Predictor - Change Detection")
    print("=" * 60)

    # Initialize systems
    preprocessor = SatellitePreprocessor()
    detector = ChangeDetector()

    # Test regions
    regions = ['amazon']  # Start with one region for demo

    for region in regions:
        try:
            print(f"\n Analyzing changes in {region}")

            # Load processed data
            processed_dir = Path("data/processed") / region
            if not processed_dir.exists():
                print(f"  No processed data found for {region}. Run preprocessing first.")
                continue

            # Load multiple indices
            data_dict = {}
            for index in ['ndvi', 'ndbi', 'mndwi']:
                try:
                    data_file = processed_dir / f"{index}_processed.nc"
                    if data_file.exists():
                        data_dict[index] = xr.open_dataarray(data_file)
                        print(f"   Loaded {index} data: {data_dict[index].shape}")
                except Exception as e:
                    print(f"    Could not load {index}: {e}")

            if not data_dict:
                print(f"   No valid data found for {region}")
                continue

            # Run change detection
            print(f"   Running change detection algorithms...")
            results = detector.detect_all_changes(data_dict, region)

            # Display results
            print(f"   Change detection completed!")
            print(f"     📍 {len(results.change_points)} significant change points detected")
            print(f"      Summary statistics: {len(results.summary_statistics)} metrics")

            # Show top 5 change points
            if results.change_points:
                print(f"   Top 5 most significant changes:")
                for i, cp in enumerate(results.change_points[:5], 1):
                    print(f"     {i}. {cp.timestamp.strftime('%Y-%m-%d')}: "
                          f"{cp.change_type} (confidence: {cp.confidence:.3f})")

        except Exception as e:
            print(f" Error analyzing {region}: {e}")

    print(f"\n Change detection completed! Next steps:")
    print("  1. Build predictive models")
    print("  2. Create interactive visualizations")
    print("  3. Generate analysis reports")

if __name__ == "__main__":
    main()