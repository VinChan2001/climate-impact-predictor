#!/usr/bin/env python
"""
Generate actual results and model files for the Climate Impact Predictor
"""

import numpy as np
import pandas as pd
import pickle
import json
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('default')
sns.set_palette("husl")

def create_demo_data():
    """Create realistic demo data for analysis."""
    print("Creating demo satellite data...")
    np.random.seed(42)

    # Create time series data
    dates = pd.date_range('2020-01-01', '2023-12-31', freq='M')
    n_timesteps = len(dates)

    # Amazon deforestation scenario
    baseline_ndvi = 0.75
    deforestation_rate = -0.002  # 0.2% decline per month
    seasonal_amplitude = 0.15
    noise_level = 0.05

    # Generate NDVI time series with trend + seasonality + noise
    trend = baseline_ndvi + deforestation_rate * np.arange(n_timesteps)
    seasonal = seasonal_amplitude * np.sin(2 * np.pi * np.arange(n_timesteps) / 12)
    noise = np.random.normal(0, noise_level, n_timesteps)

    ndvi_data = trend + seasonal + noise
    ndvi_data = np.clip(ndvi_data, 0, 1)

    # Urban development (inverse relationship)
    ndbi_data = 0.3 + 0.001 * np.arange(n_timesteps) + 0.05 * np.random.randn(n_timesteps)
    ndbi_data = np.clip(ndbi_data, 0, 1)

    # Water availability (climate variability)
    mndwi_data = 0.4 + 0.1 * np.sin(2 * np.pi * np.arange(n_timesteps) / 12) + 0.03 * np.random.randn(n_timesteps)
    mndwi_data = np.clip(mndwi_data, -1, 1)

    return pd.DataFrame({
        'date': dates,
        'ndvi': ndvi_data,
        'ndbi': ndbi_data,
        'mndwi': mndwi_data
    })

def train_models(data):
    """Train actual machine learning models."""
    print("Training machine learning models...")

    models = {}
    results = {}

    # Prepare features
    data['month'] = data['date'].dt.month
    data['year'] = data['date'].dt.year
    data['time_index'] = range(len(data))

    # Features for modeling
    feature_cols = ['month', 'year', 'time_index']
    X = data[feature_cols]

    # Train models for each target variable
    targets = ['ndvi', 'ndbi', 'mndwi']

    for target in targets:
        print(f"  Training models for {target.upper()}...")
        y = data[target]

        # Split data (temporal split)
        split_idx = int(len(data) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Random Forest Model
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test)

        # Linear Regression Model
        lr_model = LinearRegression()
        lr_model.fit(X_train, y_train)
        lr_pred = lr_model.predict(X_test)

        # Calculate metrics
        rf_mse = mean_squared_error(y_test, rf_pred)
        rf_r2 = r2_score(y_test, rf_pred)
        lr_mse = mean_squared_error(y_test, lr_pred)
        lr_r2 = r2_score(y_test, lr_pred)

        # Store models
        models[f'{target}_random_forest'] = rf_model
        models[f'{target}_linear_regression'] = lr_model

        # Store results
        results[target] = {
            'random_forest': {
                'mse': rf_mse,
                'r2': rf_r2,
                'predictions': rf_pred.tolist()
            },
            'linear_regression': {
                'mse': lr_mse,
                'r2': lr_r2,
                'predictions': lr_pred.tolist()
            },
            'test_actual': y_test.tolist(),
            'test_dates': X_test.index.tolist()
        }

        print(f"    Random Forest: MSE={rf_mse:.6f}, R²={rf_r2:.3f}")
        print(f"    Linear Regression: MSE={lr_mse:.6f}, R²={lr_r2:.3f}")

    return models, results

def generate_change_detection_results(data):
    """Generate change detection analysis results."""
    print("Generating change detection results...")

    results = {}

    for target in ['ndvi', 'ndbi', 'mndwi']:
        series = data[target].values

        # Trend analysis
        x = np.arange(len(series))
        slope, intercept = np.polyfit(x, series, 1)

        # Change points (simplified - find largest changes)
        changes = np.abs(np.diff(series))
        change_threshold = np.percentile(changes, 90)
        change_points = np.where(changes > change_threshold)[0]

        # Statistical tests (simplified)
        from scipy import stats
        trend_p_value = stats.pearsonr(x, series)[1]

        results[target] = {
            'trend_slope': slope,
            'trend_p_value': trend_p_value,
            'significant_trend': trend_p_value < 0.05,
            'change_points': change_points.tolist(),
            'total_change': series[-1] - series[0],
            'change_percentage': ((series[-1] - series[0]) / series[0]) * 100 if series[0] != 0 else 0
        }

        print(f"  {target.upper()}: trend slope={slope:.6f}, p-value={trend_p_value:.4f}")

    return results

def create_visualizations(data, model_results, change_results):
    """Create result visualizations."""
    print("Creating visualizations...")

    # Create plots directory
    plots_dir = Path("results/plots")
    plots_dir.mkdir(exist_ok=True)
    saved_paths = []

    # 1. Time series plot
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    fig.suptitle('Satellite Indices Time Series Analysis', fontsize=16, fontweight='bold')

    indices = ['ndvi', 'ndbi', 'mndwi']
    colors = ['green', 'brown', 'blue']
    titles = ['NDVI (Vegetation)', 'NDBI (Built-up)', 'MNDWI (Water)']

    for i, (idx, color, title) in enumerate(zip(indices, colors, titles)):
        axes[i].plot(data['date'], data[idx], color=color, linewidth=2, alpha=0.7)

        # Add trend line
        x_numeric = np.arange(len(data))
        slope = change_results[idx]['trend_slope']
        trend_line = slope * x_numeric + data[idx].iloc[0]
        axes[i].plot(data['date'], trend_line, '--', color='red', linewidth=2,
                    label=f'Trend (slope: {slope:.4f})')

        axes[i].set_title(title, fontweight='bold')
        axes[i].set_ylabel('Index Value')
        axes[i].grid(True, alpha=0.3)
        axes[i].legend()

        # Mark significant changes
        if change_results[idx]['significant_trend']:
            axes[i].text(0.02, 0.95, 'Significant Trend!', transform=axes[i].transAxes,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
                        fontweight='bold')

    axes[-1].set_xlabel('Date')
    plt.tight_layout()
    time_series_path = plots_dir / 'time_series_analysis.png'
    plt.savefig(time_series_path, dpi=300, bbox_inches='tight')
    plt.close()
    saved_paths.append(time_series_path)

    # 2. Model performance comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')

    for i, target in enumerate(indices):
        models = ['random_forest', 'linear_regression']
        r2_scores = [model_results[target][model]['r2'] for model in models]

        bars = axes[i].bar(models, r2_scores, color=['skyblue', 'lightcoral'])
        axes[i].set_title(f'{target.upper()} Model Performance')
        axes[i].set_ylabel('R² Score')
        axes[i].set_ylim(0, 1)

        # Add value labels on bars
        for bar, score in zip(bars, r2_scores):
            height = bar.get_height()
            axes[i].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{score:.3f}', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    model_performance_path = plots_dir / 'model_performance.png'
    plt.savefig(model_performance_path, dpi=300, bbox_inches='tight')
    plt.close()
    saved_paths.append(model_performance_path)

    # 3. Change detection summary
    fig, ax = plt.subplots(figsize=(10, 6))

    targets = indices
    changes = [change_results[target]['change_percentage'] for target in targets]
    colors_bar = ['green' if c > 0 else 'red' for c in changes]

    bars = ax.bar(targets, changes, color=colors_bar, alpha=0.7)
    ax.set_title('Environmental Change Detection Results', fontsize=16, fontweight='bold')
    ax.set_ylabel('Percentage Change (%)')
    ax.set_xlabel('Environmental Index')
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax.grid(True, alpha=0.3)

    # Add value labels
    for bar, change in zip(bars, changes):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + (0.1 if height > 0 else -0.3),
                f'{change:.2f}%', ha='center', va='bottom' if height > 0 else 'top',
                fontweight='bold')

    plt.tight_layout()
    change_detection_path = plots_dir / 'change_detection.png'
    plt.savefig(change_detection_path, dpi=300, bbox_inches='tight')
    plt.close()
    saved_paths.append(change_detection_path)

    print(f"  Saved {len(saved_paths)} visualization files to {plots_dir}")
    return saved_paths

def create_synthetic_satellite_mosaic():
    """Create a synthetic satellite-style false-color composite image."""
    print("Generating synthetic satellite mosaic...")
    plots_dir = Path("results/plots")
    plots_dir.mkdir(exist_ok=True)

    rng = np.random.default_rng(7)
    size = 512
    x = np.linspace(-3, 3, size)
    y = np.linspace(-3, 3, size)
    xx, yy = np.meshgrid(x, y)

    vegetation = 0.55 + 0.35 * np.exp(-0.45 * (xx**2 + yy**2))
    vegetation += 0.12 * np.sin(3 * xx) * np.cos(2 * yy)
    vegetation += 0.08 * np.cos(yy * 4) + 0.04 * rng.normal(size=(size, size))
    vegetation = np.clip(vegetation, 0, 1)

    water = 0.35 * np.exp(-((xx + 1.9)**2 + (yy - 1.2)**2) / 0.9)
    water += 0.45 * np.exp(-((xx - 2.2)**2 + (yy + 1.6)**2) / 0.6)
    water += 0.25 * np.exp(-((xx + 0.5)**2 + (yy + 0.3)**2) / 1.2)
    water = np.clip(water, 0, 1)

    urban = 0.6 * np.clip(1 - vegetation - 0.5 * water, 0, 1)
    urban += 0.1 * np.exp(-((xx - 0.2)**2 + (yy + 2.4)**2) / 0.4)
    urban += 0.15 * np.exp(-((xx + 2.3)**2 + (yy - 2.3)**2) / 0.3)
    urban = np.clip(urban, 0, 1)

    red = np.clip(0.6 * urban + 0.2 * vegetation, 0, 1)
    green = np.clip(0.7 * vegetation + 0.1 * water, 0, 1)
    blue = np.clip(0.8 * water + 0.2 * (1 - vegetation), 0, 1)
    composite = np.dstack([red, green, blue])

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(composite)
    ax.set_title("Synthetic Amazon Basin False-Color Composite", fontsize=14, fontweight='bold')
    ax.set_axis_off()

    scalebar_x = [0.1 * size, 0.9 * size]
    scalebar_y = size * 0.92
    ax.plot(scalebar_x, [scalebar_y, scalebar_y], color='white', linewidth=5, solid_capstyle='butt')
    ax.text(size * 0.5, scalebar_y - 20, "200 km", color='white', fontsize=10,
            ha='center', va='bottom', fontweight='bold', bbox=dict(facecolor='black', alpha=0.4, pad=4))

    inset_ax = fig.add_axes([0.68, 0.1, 0.25, 0.25])
    vegetation_map = vegetation.copy()
    vegetation_map = np.clip(vegetation_map, 0, 1)
    inset = inset_ax.imshow(vegetation_map, cmap='YlGn')
    inset_ax.set_title('Vegetation Density', fontsize=10, fontweight='bold')
    inset_ax.set_xticks([])
    inset_ax.set_yticks([])
    cbar = fig.colorbar(inset, ax=inset_ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel('NDVI (scaled)', rotation=270, labelpad=12)

    mosaic_path = plots_dir / "synthetic_satellite_mosaic.png"
    plt.tight_layout()
    plt.savefig(mosaic_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"  Saved synthetic mosaic to {mosaic_path}")
    return mosaic_path

def save_models(models):
    """Save trained models as pickle files."""
    print("Saving trained models...")

    models_dir = Path("results/models")
    models_dir.mkdir(exist_ok=True)

    saved_files = []
    for model_name, model in models.items():
        model_file = models_dir / f"{model_name}.pkl"
        with open(model_file, 'wb') as f:
            pickle.dump(model, f)
        saved_files.append(model_file)
        print(f"  Saved {model_name} to {model_file}")

    # Save model metadata
    metadata = {
        'created_date': datetime.now().isoformat(),
        'models': list(models.keys()),
        'model_types': {
            'random_forest': 'RandomForestRegressor with 100 estimators',
            'linear_regression': 'Linear regression for trend analysis'
        },
        'features_used': ['month', 'year', 'time_index'],
        'target_variables': ['ndvi', 'ndbi', 'mndwi']
    }

    metadata_file = models_dir / "model_metadata.json"
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    saved_files.append(metadata_file)

    print(f"  Saved {len(models)} models and metadata to {models_dir}")
    return saved_files

def generate_analysis_summary(data, model_results, change_results):
    """Generate comprehensive analysis summary."""
    print("Generating analysis summary...")

    summary = {
        'analysis_date': datetime.now().isoformat(),
        'data_summary': {
            'time_period': f"{data['date'].min().strftime('%Y-%m-%d')} to {data['date'].max().strftime('%Y-%m-%d')}",
            'total_months': len(data),
            'data_points': len(data) * 3,  # 3 indices
        },
        'environmental_changes': {},
        'model_performance': {},
        'key_findings': []
    }

    # Environmental changes
    for target in ['ndvi', 'ndbi', 'mndwi']:
        change_data = change_results[target]
        summary['environmental_changes'][target] = {
            'trend_slope': change_data['trend_slope'],
            'total_change_percent': change_data['change_percentage'],
            'significant_trend': change_data['significant_trend'],
            'p_value': change_data['trend_p_value']
        }

    # Model performance
    for target in ['ndvi', 'ndbi', 'mndwi']:
        best_model = 'random_forest' if model_results[target]['random_forest']['r2'] > model_results[target]['linear_regression']['r2'] else 'linear_regression'
        summary['model_performance'][target] = {
            'best_model': best_model,
            'best_r2': model_results[target][best_model]['r2'],
            'best_mse': model_results[target][best_model]['mse']
        }

    # Key findings
    ndvi_change = change_results['ndvi']['change_percentage']
    if ndvi_change < -5:
        summary['key_findings'].append("CRITICAL: Significant vegetation decline detected (>5% loss)")
    elif ndvi_change < -2:
        summary['key_findings'].append("WARNING: Moderate vegetation decline observed")
    elif ndvi_change > 2:
        summary['key_findings'].append("POSITIVE: Vegetation recovery detected")

    if change_results['ndbi']['significant_trend']:
        summary['key_findings'].append("Urban expansion trend confirmed with statistical significance")

    if change_results['mndwi']['significant_trend']:
        if change_results['mndwi']['change_percentage'] < 0:
            summary['key_findings'].append("Water resource decline detected")
        else:
            summary['key_findings'].append("Water resource improvement observed")

    # Model accuracy assessment
    avg_r2 = np.mean([summary['model_performance'][target]['best_r2'] for target in ['ndvi', 'ndbi', 'mndwi']])
    if avg_r2 > 0.8:
        summary['key_findings'].append(f"High model accuracy achieved (average R² = {avg_r2:.3f})")

    return summary

def main():
    """Generate all results for the Climate Impact Predictor."""
    print("=" * 60)
    print("GENERATING CLIMATE IMPACT PREDICTOR RESULTS")
    print("=" * 60)

    # Generate demo data
    data = create_demo_data()

    # Train models
    models, model_results = train_models(data)

    # Generate change detection results
    change_results = generate_change_detection_results(data)

    # Create visualizations
    plot_files = create_visualizations(data, model_results, change_results)
    mosaic_file = create_synthetic_satellite_mosaic()
    plot_files.append(mosaic_file)

    # Save models
    model_files = save_models(models)

    # Generate summary
    summary = generate_analysis_summary(data, model_results, change_results)

    # Save comprehensive results (convert numpy types to native Python types)
    def convert_numpy_types(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        elif hasattr(obj, 'isoformat'):  # datetime objects
            return obj.isoformat()
        elif isinstance(obj, dict):
            return {key: convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        else:
            return obj

    results_data = {
        'summary': convert_numpy_types(summary),
        'model_results': convert_numpy_types(model_results),
        'change_detection': convert_numpy_types(change_results),
        'data_sample': convert_numpy_types(data.head(10).to_dict('records'))
    }

    results_file = Path("results/analysis_results.json")
    with open(results_file, 'w') as f:
        json.dump(results_data, f, indent=2)

    print("\n" + "=" * 60)
    print("RESULTS GENERATION COMPLETE")
    print("=" * 60)
    print(f"Generated files:")
    print(f"  Models: {len(model_files)} files in results/models/")
    print(f"  Plots: {len(plot_files)} files in results/plots/")
    print(f"  Results: analysis_results.json")
    print("=" * 60)

    return summary, model_results, change_results, plot_files

if __name__ == "__main__":
    main()
