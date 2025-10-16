"""
Predictive Models for Climate Impact Forecasting
Implements multiple forecasting models to predict future environmental changes
"""

import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional, Union, Any
import warnings
warnings.filterwarnings('ignore')

# Time series forecasting
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# Machine Learning
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

# Deep Learning
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow not available. LSTM models will be disabled.")

# Facebook Prophet
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    try:
        from fbprophet import Prophet
        PROPHET_AVAILABLE = True
    except ImportError:
        PROPHET_AVAILABLE = False
        print("Prophet not available. Prophet models will be disabled.")

import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass
import joblib

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ForecastResult:
    """Container for forecast results."""
    predictions: np.ndarray
    confidence_intervals: Tuple[np.ndarray, np.ndarray]
    model_name: str
    metrics: Dict[str, float]
    feature_importance: Optional[Dict[str, float]] = None

@dataclass
class ModelEvaluationResults:
    """Container for model evaluation results."""
    mae: float
    mse: float
    rmse: float
    r2: float
    mape: float

class ClimatePredictor:
    """
    Comprehensive climate impact prediction system using multiple forecasting methods.
    """

    def __init__(self, forecast_horizon: int = 24, validation_split: float = 0.2):
        """
        Initialize the climate predictor.

        Args:
            forecast_horizon: Number of time steps to forecast into the future
            validation_split: Fraction of data to use for validation
        """
        self.forecast_horizon = forecast_horizon
        self.validation_split = validation_split
        self.models = {}
        self.scalers = {}

    def prepare_time_series_data(self, data: xr.DataArray) -> pd.DataFrame:
        """
        Prepare time series data for modeling by converting to DataFrame
        and handling missing values.
        """
        logger.info("Preparing time series data for modeling")

        # Convert to DataFrame
        df = data.to_dataframe('value').reset_index()
        df = df.pivot_table(index='time', columns=['y', 'x'], values='value')

        # Remove columns (pixels) with too many missing values
        missing_threshold = 0.3
        valid_columns = df.columns[df.isnull().sum() / len(df) < missing_threshold]
        df = df[valid_columns]

        # Interpolate remaining missing values
        df = df.interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')

        logger.info(f"Prepared data shape: {df.shape}")
        return df

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create additional features for machine learning models.
        """
        logger.info("Creating additional features")

        # Create time-based features
        df_features = pd.DataFrame(index=df.index)

        # Temporal features
        df_features['year'] = df.index.year
        df_features['month'] = df.index.month
        df_features['season'] = df.index.month % 12 // 3 + 1
        df_features['day_of_year'] = df.index.dayofyear

        # Cyclical encoding for seasonality
        df_features['month_sin'] = np.sin(2 * np.pi * df.index.month / 12)
        df_features['month_cos'] = np.cos(2 * np.pi * df.index.month / 12)

        # Lagged features (using mean across all pixels)
        df_mean = df.mean(axis=1)
        for lag in [1, 3, 6, 12]:
            if len(df_mean) > lag:
                df_features[f'lag_{lag}'] = df_mean.shift(lag)

        # Rolling statistics
        for window in [3, 6, 12]:
            if len(df_mean) > window:
                df_features[f'rolling_mean_{window}'] = df_mean.rolling(window=window).mean()
                df_features[f'rolling_std_{window}'] = df_mean.rolling(window=window).std()

        # Trend features
        if len(df_mean) > 12:
            df_features['trend'] = range(len(df_features))
            df_features['trend_squared'] = df_features['trend'] ** 2

        # Fill any remaining NaN values
        df_features = df_features.fillna(method='bfill').fillna(method='ffill')

        logger.info(f"Created {df_features.shape[1]} additional features")
        return df_features

    def arima_forecast(self, series: pd.Series, steps: int = None) -> ForecastResult:
        """
        ARIMA time series forecasting for a single pixel time series.
        """
        if steps is None:
            steps = self.forecast_horizon

        try:
            # Auto-select ARIMA parameters (simplified)
            model = ARIMA(series, order=(1, 1, 1))
            fitted_model = model.fit()

            # Generate forecast
            forecast = fitted_model.forecast(steps=steps)
            conf_int = fitted_model.get_forecast(steps=steps).conf_int()

            # Calculate metrics on training data
            fitted_values = fitted_model.fittedvalues
            metrics = self._calculate_metrics(series[1:], fitted_values)  # Skip first value due to differencing

            return ForecastResult(
                predictions=forecast.values,
                confidence_intervals=(conf_int.iloc[:, 0].values, conf_int.iloc[:, 1].values),
                model_name="ARIMA",
                metrics=metrics
            )

        except Exception as e:
            logger.warning(f"ARIMA model failed: {e}")
            # Return naive forecast as fallback
            last_value = series.iloc[-1]
            predictions = np.full(steps, last_value)
            return ForecastResult(
                predictions=predictions,
                confidence_intervals=(predictions * 0.9, predictions * 1.1),
                model_name="ARIMA_fallback",
                metrics={'mse': float('inf')}
            )

    def prophet_forecast(self, series: pd.Series, steps: int = None) -> ForecastResult:
        """
        Facebook Prophet forecasting for a single pixel time series.
        """
        if not PROPHET_AVAILABLE or steps is None:
            steps = self.forecast_horizon

        try:
            # Prepare data for Prophet
            df_prophet = pd.DataFrame({
                'ds': series.index,
                'y': series.values
            })

            # Initialize and fit Prophet model
            model = Prophet(
                yearly_seasonality=True,
                weekly_seasonality=False,
                daily_seasonality=False,
                changepoint_prior_scale=0.05
            )

            model.fit(df_prophet)

            # Create future dataframe
            future = model.make_future_dataframe(periods=steps, freq='M')
            forecast = model.predict(future)

            # Extract predictions and confidence intervals
            predictions = forecast['yhat'].iloc[-steps:].values
            lower_ci = forecast['yhat_lower'].iloc[-steps:].values
            upper_ci = forecast['yhat_upper'].iloc[-steps:].values

            # Calculate metrics on training data
            train_predictions = forecast['yhat'].iloc[:-steps].values
            metrics = self._calculate_metrics(series.values, train_predictions)

            return ForecastResult(
                predictions=predictions,
                confidence_intervals=(lower_ci, upper_ci),
                model_name="Prophet",
                metrics=metrics
            )

        except Exception as e:
            logger.warning(f"Prophet model failed: {e}")
            # Return naive forecast as fallback
            last_value = series.iloc[-1]
            predictions = np.full(steps, last_value)
            return ForecastResult(
                predictions=predictions,
                confidence_intervals=(predictions * 0.9, predictions * 1.1),
                model_name="Prophet_fallback",
                metrics={'mse': float('inf')}
            )

    def lstm_forecast(self, series: pd.Series, steps: int = None, sequence_length: int = 12) -> ForecastResult:
        """
        LSTM neural network forecasting for a single pixel time series.
        """
        if not TF_AVAILABLE or steps is None:
            steps = self.forecast_horizon

        try:
            # Prepare data for LSTM
            scaler = MinMaxScaler()
            scaled_data = scaler.fit_transform(series.values.reshape(-1, 1)).flatten()

            # Create sequences
            X, y = [], []
            for i in range(sequence_length, len(scaled_data)):
                X.append(scaled_data[i-sequence_length:i])
                y.append(scaled_data[i])

            X, y = np.array(X), np.array(y)

            if len(X) < 10:  # Need sufficient data
                raise ValueError("Insufficient data for LSTM")

            # Train-test split (temporal)
            split_idx = int(len(X) * (1 - self.validation_split))
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]

            # Build LSTM model
            model = keras.Sequential([
                layers.LSTM(50, return_sequences=True, input_shape=(sequence_length, 1)),
                layers.Dropout(0.2),
                layers.LSTM(50, return_sequences=False),
                layers.Dropout(0.2),
                layers.Dense(25),
                layers.Dense(1)
            ])

            model.compile(optimizer='adam', loss='mse')

            # Train model
            X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
            X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

            model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)

            # Generate predictions
            last_sequence = scaled_data[-sequence_length:]
            predictions = []

            for _ in range(steps):
                pred_input = last_sequence.reshape(1, sequence_length, 1)
                pred = model.predict(pred_input, verbose=0)[0, 0]
                predictions.append(pred)

                # Update sequence for next prediction
                last_sequence = np.append(last_sequence[1:], pred)

            # Inverse transform predictions
            predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()

            # Calculate confidence intervals (simple approach)
            train_predictions = model.predict(X_train, verbose=0).flatten()
            train_predictions = scaler.inverse_transform(train_predictions.reshape(-1, 1)).flatten()
            residuals_std = np.std(series.values[:split_idx] - train_predictions)

            lower_ci = predictions - 1.96 * residuals_std
            upper_ci = predictions + 1.96 * residuals_std

            # Calculate metrics
            metrics = self._calculate_metrics(series.values[:split_idx], train_predictions)

            return ForecastResult(
                predictions=predictions,
                confidence_intervals=(lower_ci, upper_ci),
                model_name="LSTM",
                metrics=metrics
            )

        except Exception as e:
            logger.warning(f"LSTM model failed: {e}")
            # Return naive forecast as fallback
            last_value = series.iloc[-1]
            predictions = np.full(steps, last_value)
            return ForecastResult(
                predictions=predictions,
                confidence_intervals=(predictions * 0.9, predictions * 1.1),
                model_name="LSTM_fallback",
                metrics={'mse': float('inf')}
            )

    def random_forest_forecast(self, df: pd.DataFrame, target_column: str,
                             features: pd.DataFrame, steps: int = None) -> ForecastResult:
        """
        Random Forest forecasting using engineered features.
        """
        if steps is None:
            steps = self.forecast_horizon

        try:
            # Prepare data
            y = df[target_column].values
            X = features.values

            # Remove rows with NaN values
            valid_mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
            X = X[valid_mask]
            y = y[valid_mask]

            if len(X) < 10:
                raise ValueError("Insufficient data for Random Forest")

            # Train-test split (temporal)
            split_idx = int(len(X) * (1 - self.validation_split))
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]

            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Train Random Forest
            model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
            model.fit(X_train_scaled, y_train)

            # Generate future features (simplified approach)
            last_features = X_test_scaled[-1:] if len(X_test_scaled) > 0 else X_train_scaled[-1:]
            predictions = []

            for i in range(steps):
                pred = model.predict(last_features)[0]
                predictions.append(pred)

                # Update features for next prediction (simplified)
                # In practice, you'd need to properly update time-based features
                new_features = last_features.copy()
                if len(new_features[0]) > 4:  # If we have lag features
                    new_features[0][4] = pred  # Update lag_1 feature
                last_features = new_features

            predictions = np.array(predictions)

            # Calculate confidence intervals using prediction variance
            # (simplified approach using ensemble variance)
            tree_predictions = np.array([tree.predict(last_features) for tree in model.estimators_[:10]])
            pred_std = np.std(tree_predictions, axis=0)
            lower_ci = predictions - 1.96 * pred_std.mean()
            upper_ci = predictions + 1.96 * pred_std.mean()

            # Calculate metrics
            train_predictions = model.predict(X_train_scaled)
            metrics = self._calculate_metrics(y_train, train_predictions)

            # Feature importance
            feature_names = [f'feature_{i}' for i in range(X.shape[1])]
            feature_importance = dict(zip(feature_names, model.feature_importances_))

            return ForecastResult(
                predictions=predictions,
                confidence_intervals=(lower_ci, upper_ci),
                model_name="RandomForest",
                metrics=metrics,
                feature_importance=feature_importance
            )

        except Exception as e:
            logger.warning(f"Random Forest model failed: {e}")
            # Return naive forecast as fallback
            last_value = df[target_column].iloc[-1]
            predictions = np.full(steps, last_value)
            return ForecastResult(
                predictions=predictions,
                confidence_intervals=(predictions * 0.9, predictions * 1.1),
                model_name="RandomForest_fallback",
                metrics={'mse': float('inf')}
            )

    def ensemble_forecast(self, individual_forecasts: List[ForecastResult]) -> ForecastResult:
        """
        Combine multiple forecasts using weighted ensemble based on model performance.
        """
        logger.info("Creating ensemble forecast")

        # Calculate weights based on inverse MSE (lower MSE = higher weight)
        weights = []
        for forecast in individual_forecasts:
            mse = forecast.metrics.get('mse', float('inf'))
            if mse == 0:
                weight = 1.0
            elif mse == float('inf'):
                weight = 0.001
            else:
                weight = 1.0 / mse
            weights.append(weight)

        # Normalize weights
        total_weight = sum(weights)
        if total_weight > 0:
            weights = [w / total_weight for w in weights]
        else:
            weights = [1.0 / len(individual_forecasts)] * len(individual_forecasts)

        # Weighted average of predictions
        ensemble_predictions = np.zeros_like(individual_forecasts[0].predictions)
        for forecast, weight in zip(individual_forecasts, weights):
            ensemble_predictions += weight * forecast.predictions

        # Weighted average of confidence intervals
        lower_ci = np.zeros_like(individual_forecasts[0].confidence_intervals[0])
        upper_ci = np.zeros_like(individual_forecasts[0].confidence_intervals[1])

        for forecast, weight in zip(individual_forecasts, weights):
            lower_ci += weight * forecast.confidence_intervals[0]
            upper_ci += weight * forecast.confidence_intervals[1]

        # Average metrics (weighted)
        ensemble_metrics = {}
        metric_names = ['mae', 'mse', 'rmse', 'r2', 'mape']
        for metric in metric_names:
            if all(metric in f.metrics for f in individual_forecasts):
                weighted_metric = sum(w * f.metrics[metric] for w, f in zip(weights, individual_forecasts))
                ensemble_metrics[metric] = weighted_metric

        return ForecastResult(
            predictions=ensemble_predictions,
            confidence_intervals=(lower_ci, upper_ci),
            model_name="Ensemble",
            metrics=ensemble_metrics
        )

    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate evaluation metrics."""
        try:
            # Remove NaN values
            mask = ~(np.isnan(y_true) | np.isnan(y_pred))
            y_true_clean = y_true[mask]
            y_pred_clean = y_pred[mask]

            if len(y_true_clean) == 0:
                return {'mae': float('inf'), 'mse': float('inf'), 'rmse': float('inf'), 'r2': 0, 'mape': float('inf')}

            mae = mean_absolute_error(y_true_clean, y_pred_clean)
            mse = mean_squared_error(y_true_clean, y_pred_clean)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_true_clean, y_pred_clean)

            # MAPE (handle division by zero)
            mape = np.mean(np.abs((y_true_clean - y_pred_clean) / (y_true_clean + 1e-8))) * 100

            return {
                'mae': float(mae),
                'mse': float(mse),
                'rmse': float(rmse),
                'r2': float(r2),
                'mape': float(mape)
            }
        except Exception as e:
            logger.warning(f"Error calculating metrics: {e}")
            return {'mae': float('inf'), 'mse': float('inf'), 'rmse': float('inf'), 'r2': 0, 'mape': float('inf')}

    def forecast_region(self, data: xr.DataArray, region: str,
                       methods: List[str] = None) -> Dict[str, Any]:
        """
        Generate comprehensive forecasts for a region using multiple methods.
        """
        if methods is None:
            methods = ['arima', 'prophet', 'lstm', 'random_forest', 'ensemble']

        logger.info(f"Generating forecasts for {region} using methods: {methods}")

        # Prepare data
        df = self.prepare_time_series_data(data)
        features = self.create_features(df)

        # Calculate regional average (for demonstration)
        regional_mean = df.mean(axis=1)
        regional_mean.name = 'regional_mean'

        results = {
            'region': region,
            'forecasts': {},
            'data_summary': {
                'shape': df.shape,
                'time_range': (str(df.index.min()), str(df.index.max())),
                'missing_data_pct': df.isnull().sum().sum() / df.size * 100
            }
        }

        individual_forecasts = []

        # Run individual methods
        if 'arima' in methods:
            try:
                arima_result = self.arima_forecast(regional_mean)
                results['forecasts']['arima'] = arima_result
                individual_forecasts.append(arima_result)
                logger.info(f" ARIMA forecast completed (MSE: {arima_result.metrics['mse']:.4f})")
            except Exception as e:
                logger.warning(f" ARIMA forecast failed: {e}")

        if 'prophet' in methods and PROPHET_AVAILABLE:
            try:
                prophet_result = self.prophet_forecast(regional_mean)
                results['forecasts']['prophet'] = prophet_result
                individual_forecasts.append(prophet_result)
                logger.info(f" Prophet forecast completed (MSE: {prophet_result.metrics['mse']:.4f})")
            except Exception as e:
                logger.warning(f" Prophet forecast failed: {e}")

        if 'lstm' in methods and TF_AVAILABLE:
            try:
                lstm_result = self.lstm_forecast(regional_mean)
                results['forecasts']['lstm'] = lstm_result
                individual_forecasts.append(lstm_result)
                logger.info(f" LSTM forecast completed (MSE: {lstm_result.metrics['mse']:.4f})")
            except Exception as e:
                logger.warning(f" LSTM forecast failed: {e}")

        if 'random_forest' in methods:
            try:
                rf_result = self.random_forest_forecast(
                    pd.DataFrame({'target': regional_mean}), 'target', features
                )
                results['forecasts']['random_forest'] = rf_result
                individual_forecasts.append(rf_result)
                logger.info(f" Random Forest forecast completed (MSE: {rf_result.metrics['mse']:.4f})")
            except Exception as e:
                logger.warning(f" Random Forest forecast failed: {e}")

        # Create ensemble if multiple models succeeded
        if 'ensemble' in methods and len(individual_forecasts) > 1:
            try:
                ensemble_result = self.ensemble_forecast(individual_forecasts)
                results['forecasts']['ensemble'] = ensemble_result
                logger.info(f" Ensemble forecast completed (MSE: {ensemble_result.metrics['mse']:.4f})")
            except Exception as e:
                logger.warning(f" Ensemble forecast failed: {e}")

        # Generate forecast summary
        results['forecast_summary'] = self._create_forecast_summary(results['forecasts'])

        return results

    def _create_forecast_summary(self, forecasts: Dict[str, ForecastResult]) -> Dict[str, Any]:
        """Create summary of forecast results."""
        summary = {
            'best_model': None,
            'forecast_horizon': self.forecast_horizon,
            'model_comparison': {}
        }

        # Find best model based on MSE
        best_mse = float('inf')
        for method_name, forecast in forecasts.items():
            mse = forecast.metrics.get('mse', float('inf'))
            summary['model_comparison'][method_name] = {
                'mse': mse,
                'mae': forecast.metrics.get('mae', float('inf')),
                'r2': forecast.metrics.get('r2', 0)
            }

            if mse < best_mse:
                best_mse = mse
                summary['best_model'] = method_name

        # Calculate forecast statistics
        if forecasts:
            best_forecast = forecasts[summary['best_model']]
            summary['predictions_mean'] = float(np.mean(best_forecast.predictions))
            summary['predictions_trend'] = float(np.polyfit(range(len(best_forecast.predictions)),
                                                          best_forecast.predictions, 1)[0])

        return summary

    def save_models(self, results: Dict[str, Any], output_dir: str):
        """Save trained models to disk."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save forecast results
        results_file = output_path / f"{results['region']}_forecast_results.joblib"
        joblib.dump(results, results_file)

        logger.info(f"Models and results saved to {output_path}")

def main():
    """Demonstrate the predictive modeling system."""
    print(" Climate Impact Predictor - Predictive Modeling")
    print("=" * 60)

    # Initialize predictor
    predictor = ClimatePredictor(forecast_horizon=12)  # 12 months ahead

    # Test regions
    regions = ['amazon']

    for region in regions:
        try:
            print(f"\n Generating forecasts for {region}")

            # Load processed data
            processed_dir = Path("data/processed") / region
            if not processed_dir.exists():
                print(f"  No processed data found for {region}. Run preprocessing first.")
                continue

            # Load NDVI data for demonstration
            ndvi_file = processed_dir / "ndvi_processed.nc"
            if not ndvi_file.exists():
                print(f"  No NDVI data found for {region}")
                continue

            data = xr.open_dataarray(ndvi_file)
            print(f"   Loaded data: {data.shape}")

            # Generate forecasts
            print(f"   Running forecast models...")
            results = predictor.forecast_region(data, region)

            # Display results
            print(f"   Forecasting completed!")
            print(f"      {len(results['forecasts'])} models trained")
            print(f"      Best model: {results['forecast_summary']['best_model']}")

            # Show model comparison
            if results['forecast_summary']['model_comparison']:
                print(f"   Model Performance (MSE):")
                for model, metrics in results['forecast_summary']['model_comparison'].items():
                    print(f"     {model:12} | MSE: {metrics['mse']:.6f} | R²: {metrics['r2']:.3f}")

            # Save results
            output_dir = Path("results/models")
            predictor.save_models(results, output_dir)
            print(f"   Results saved to {output_dir}")

        except Exception as e:
            print(f" Error forecasting {region}: {e}")

    print(f"\n Predictive modeling completed! Next steps:")
    print("  1. Create interactive visualizations")
    print("  2. Add socioeconomic impact analysis")
    print("  3. Generate comprehensive reports")

if __name__ == "__main__":
    main()