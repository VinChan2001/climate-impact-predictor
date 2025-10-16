"""
Socioeconomic Impact Analysis Module
Analyzes the socioeconomic implications of environmental changes detected from satellite data
"""

import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
import logging
from typing import Dict, List, Tuple, Optional, Any
import requests
import json
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class SocioeconomicIndicator:
    """Represents a socioeconomic indicator and its relationship to environmental change."""
    name: str
    current_value: float
    baseline_value: float
    change_percentage: float
    impact_severity: str  # 'low', 'medium', 'high', 'critical'
    affected_population: Optional[int] = None
    economic_impact_usd: Optional[float] = None

@dataclass
class RegionalImpactAssessment:
    """Comprehensive assessment of regional socioeconomic impacts."""
    region: str
    total_population: int
    gdp_per_capita: float
    poverty_rate: float
    climate_vulnerability_index: float
    indicators: List[SocioeconomicIndicator]
    recommendations: List[str]
    priority_actions: List[str]

class SocioeconomicAnalyzer:
    """
    Analyzes socioeconomic impacts of environmental changes using satellite data
    and socioeconomic indicators.
    """

    def __init__(self):
        """Initialize the socioeconomic analyzer."""
        self.region_configs = self._load_region_configurations()
        self.impact_models = self._initialize_impact_models()

    def _load_region_configurations(self) -> Dict[str, Dict]:
        """Load regional socioeconomic baseline data."""
        # In a real implementation, this would load from external APIs or databases
        # For demonstration, we'll use realistic baseline data
        return {
            'amazon': {
                'population': 33000000,  # Amazon basin population
                'gdp_per_capita': 8500,
                'poverty_rate': 0.25,
                'main_industries': ['agriculture', 'forestry', 'mining', 'ecotourism'],
                'indigenous_population': 400000,
                'forest_dependent_population': 15000000,
                'agricultural_employment': 0.35,
                'climate_vulnerability': 0.75,
                'baseline_forest_cover': 0.80,
                'baseline_agricultural_productivity': 1.0
            },
            'california': {
                'population': 39500000,
                'gdp_per_capita': 75000,
                'poverty_rate': 0.12,
                'main_industries': ['technology', 'agriculture', 'entertainment', 'tourism'],
                'agricultural_employment': 0.08,
                'water_dependent_industries': 0.15,
                'climate_vulnerability': 0.65,
                'baseline_water_availability': 1.0,
                'drought_frequency': 0.3
            },
            'bangladesh': {
                'population': 165000000,
                'gdp_per_capita': 2500,
                'poverty_rate': 0.24,
                'main_industries': ['textiles', 'agriculture', 'fisheries', 'remittances'],
                'agricultural_employment': 0.40,
                'flood_prone_population': 50000000,
                'climate_vulnerability': 0.90,
                'baseline_agricultural_productivity': 1.0,
                'sea_level_vulnerability': 0.85
            }
        }

    def _initialize_impact_models(self) -> Dict[str, callable]:
        """Initialize impact assessment models for different sectors."""
        return {
            'agriculture': self._calculate_agricultural_impact,
            'water_resources': self._calculate_water_impact,
            'forestry': self._calculate_forestry_impact,
            'urban_development': self._calculate_urban_impact,
            'public_health': self._calculate_health_impact,
            'economic': self._calculate_economic_impact
        }

    def analyze_regional_impacts(self, region: str, environmental_data: Dict[str, xr.DataArray],
                               change_detection_results: Dict,
                               precomputed_env_changes: Optional[Dict[str, float]] = None
                               ) -> RegionalImpactAssessment:
        """
        Perform comprehensive socioeconomic impact analysis for a region.
        """
        logger.info(f"Analyzing socioeconomic impacts for {region}")

        # Get regional configuration
        if region not in self.region_configs:
            raise ValueError(f"Region {region} not configured")

        config = self.region_configs[region]
        indicators = []

        # Calculate environmental change metrics
        if precomputed_env_changes is not None:
            env_changes = precomputed_env_changes
        else:
            env_changes = self._calculate_environmental_changes(environmental_data)

        # Run impact models for each sector
        for sector, model_func in self.impact_models.items():
            try:
                sector_indicators = model_func(region, config, env_changes, change_detection_results)
                indicators.extend(sector_indicators)
                logger.info(f" {sector} impact analysis completed")
            except Exception as e:
                logger.warning(f" Error in {sector} impact analysis: {e}")

        # Calculate overall climate vulnerability
        vulnerability = self._calculate_climate_vulnerability_index(config, env_changes)

        # Generate recommendations and priority actions
        recommendations = self._generate_recommendations(indicators, env_changes, config)
        priority_actions = self._identify_priority_actions(indicators, vulnerability)

        return RegionalImpactAssessment(
            region=region,
            total_population=config['population'],
            gdp_per_capita=config['gdp_per_capita'],
            poverty_rate=config['poverty_rate'],
            climate_vulnerability_index=vulnerability,
            indicators=indicators,
            recommendations=recommendations,
            priority_actions=priority_actions
        )

    def _calculate_environmental_changes(self, environmental_data: Dict[str, xr.DataArray]) -> Dict[str, float]:
        """Calculate key environmental change metrics from satellite data."""
        changes = {}

        for index_name, data in environmental_data.items():
            # Calculate regional mean time series
            regional_mean = data.mean(dim=['y', 'x'])

            if len(regional_mean) >= 24:  # At least 2 years of data
                # Calculate annual change rate
                first_year = regional_mean[:12].mean()
                last_year = regional_mean[-12:].mean()
                annual_change = float((last_year - first_year) / first_year * 100)
                changes[f'{index_name}_annual_change_pct'] = annual_change

                # Calculate trend
                x = np.arange(len(regional_mean))
                trend = float(np.polyfit(x, regional_mean.values, 1)[0])
                changes[f'{index_name}_trend'] = trend

                # Current value
                changes[f'{index_name}_current'] = float(regional_mean[-1])

        # Derived indicators
        if 'ndvi_annual_change_pct' in changes:
            changes['forest_loss_rate'] = max(0, -changes['ndvi_annual_change_pct'])

        if 'ndbi_annual_change_pct' in changes:
            changes['urbanization_rate'] = max(0, changes['ndbi_annual_change_pct'])

        if 'mndwi_annual_change_pct' in changes:
            changes['water_change_rate'] = changes['mndwi_annual_change_pct']

        return changes

    def _calculate_agricultural_impact(self, region: str, config: Dict,
                                     env_changes: Dict, change_results: Dict) -> List[SocioeconomicIndicator]:
        """Calculate impacts on agricultural sector."""
        indicators = []

        # Agricultural productivity impact from vegetation changes
        if 'ndvi_annual_change_pct' in env_changes:
            ndvi_change = env_changes['ndvi_annual_change_pct']

            # Model: 1% NDVI decline = 2% agricultural productivity decline
            productivity_change = ndvi_change * 2.0
            baseline_productivity = config.get('baseline_agricultural_productivity', 1.0)
            current_productivity = baseline_productivity * (1 + productivity_change / 100)

            # Calculate economic impact
            agricultural_gdp = config['gdp_per_capita'] * config['population'] * config.get('agricultural_employment', 0.2)
            economic_impact = agricultural_gdp * (productivity_change / 100)

            # Determine severity
            if abs(productivity_change) < 2:
                severity = 'low'
            elif abs(productivity_change) < 5:
                severity = 'medium'
            elif abs(productivity_change) < 10:
                severity = 'high'
            else:
                severity = 'critical'

            indicators.append(SocioeconomicIndicator(
                name="Agricultural Productivity",
                current_value=current_productivity,
                baseline_value=baseline_productivity,
                change_percentage=productivity_change,
                impact_severity=severity,
                affected_population=int(config['population'] * config.get('agricultural_employment', 0.2)),
                economic_impact_usd=economic_impact
            ))

        # Food security impact
        if 'forest_loss_rate' in env_changes:
            forest_loss = env_changes['forest_loss_rate']

            # Model: Forest loss affects food security through ecosystem services
            food_security_impact = forest_loss * 0.5  # 1% forest loss = 0.5% food security decline

            food_insecure_population = int(config['population'] * config['poverty_rate'])
            additional_food_insecure = int(food_insecure_population * food_security_impact / 100)

            severity = 'medium' if forest_loss > 2 else 'low'

            indicators.append(SocioeconomicIndicator(
                name="Food Security Risk",
                current_value=config['poverty_rate'] + food_security_impact/100,
                baseline_value=config['poverty_rate'],
                change_percentage=food_security_impact,
                impact_severity=severity,
                affected_population=additional_food_insecure
            ))

        return indicators

    def _calculate_water_impact(self, region: str, config: Dict,
                              env_changes: Dict, change_results: Dict) -> List[SocioeconomicIndicator]:
        """Calculate impacts on water resources."""
        indicators = []

        if 'water_change_rate' in env_changes:
            water_change = env_changes['water_change_rate']

            # Water availability impact
            baseline_availability = config.get('baseline_water_availability', 1.0)
            current_availability = baseline_availability * (1 + water_change / 100)

            # Economic impact (water-dependent industries)
            water_dependent_share = config.get('water_dependent_industries', 0.1)
            economic_impact = (config['gdp_per_capita'] * config['population'] *
                             water_dependent_share * water_change / 100)

            # Affected population (assuming water stress affects urban areas more)
            affected_population = int(config['population'] * 0.6)  # Urban population

            severity = 'critical' if water_change < -10 else 'high' if water_change < -5 else 'medium'

            indicators.append(SocioeconomicIndicator(
                name="Water Resource Availability",
                current_value=current_availability,
                baseline_value=baseline_availability,
                change_percentage=water_change,
                impact_severity=severity,
                affected_population=affected_population,
                economic_impact_usd=economic_impact
            ))

        return indicators

    def _calculate_forestry_impact(self, region: str, config: Dict,
                                 env_changes: Dict, change_results: Dict) -> List[SocioeconomicIndicator]:
        """Calculate impacts on forestry and ecosystem services."""
        indicators = []

        if region == 'amazon' and 'forest_loss_rate' in env_changes:
            forest_loss = env_changes['forest_loss_rate']

            # Forest-dependent livelihoods
            forest_dependent_pop = config.get('forest_dependent_population', 0)
            affected_livelihoods = int(forest_dependent_pop * forest_loss / 100)

            # Carbon storage economic value (simplified)
            # Estimate: $50 per ton CO2, 150 tons CO2 per hectare of forest
            forest_area_lost_pct = forest_loss  # Assuming NDVI loss correlates with forest area
            amazon_area_ha = 550000000  # Amazon basin area in hectares
            area_lost_ha = amazon_area_ha * forest_area_lost_pct / 100
            carbon_value_lost = area_lost_ha * 150 * 50  # tons CO2 * price per ton

            # Ecotourism impact
            ecotourism_decline = forest_loss * 1.5  # Tourism is sensitive to forest loss

            severity = 'critical' if forest_loss > 5 else 'high' if forest_loss > 2 else 'medium'

            indicators.extend([
                SocioeconomicIndicator(
                    name="Forest-dependent Livelihoods",
                    current_value=forest_dependent_pop - affected_livelihoods,
                    baseline_value=forest_dependent_pop,
                    change_percentage=-forest_loss,
                    impact_severity=severity,
                    affected_population=affected_livelihoods
                ),
                SocioeconomicIndicator(
                    name="Ecosystem Services Value",
                    current_value=0,  # Not easily quantifiable in simple terms
                    baseline_value=0,
                    change_percentage=-forest_loss,
                    impact_severity=severity,
                    economic_impact_usd=-carbon_value_lost
                )
            ])

        return indicators

    def _calculate_urban_impact(self, region: str, config: Dict,
                              env_changes: Dict, change_results: Dict) -> List[SocioeconomicIndicator]:
        """Calculate impacts from urban expansion."""
        indicators = []

        if 'urbanization_rate' in env_changes:
            urbanization = env_changes['urbanization_rate']

            # Infrastructure pressure
            urban_population = int(config['population'] * 0.7)  # Assume 70% urban
            additional_urban_population = int(urban_population * urbanization / 100)

            # Housing pressure (simplified model)
            housing_price_increase = urbanization * 3  # 1% urbanization = 3% housing price increase

            severity = 'high' if urbanization > 3 else 'medium' if urbanization > 1 else 'low'

            indicators.extend([
                SocioeconomicIndicator(
                    name="Urban Infrastructure Pressure",
                    current_value=urban_population + additional_urban_population,
                    baseline_value=urban_population,
                    change_percentage=urbanization,
                    impact_severity=severity,
                    affected_population=additional_urban_population
                ),
                SocioeconomicIndicator(
                    name="Housing Affordability",
                    current_value=100 + housing_price_increase,  # Index: 100 = baseline
                    baseline_value=100,
                    change_percentage=housing_price_increase,
                    impact_severity=severity,
                    affected_population=urban_population
                )
            ])

        return indicators

    def _calculate_health_impact(self, region: str, config: Dict,
                               env_changes: Dict, change_results: Dict) -> List[SocioeconomicIndicator]:
        """Calculate public health impacts."""
        indicators = []

        # Air quality impact from deforestation
        if 'forest_loss_rate' in env_changes:
            forest_loss = env_changes['forest_loss_rate']

            # Model: Forest loss reduces air filtration capacity
            air_quality_decline = forest_loss * 0.8

            # Health impact: respiratory diseases
            affected_population = int(config['population'] * 0.15)  # Vulnerable populations
            health_cases = int(affected_population * air_quality_decline / 100)

            # Economic cost of health impacts
            cost_per_case = 500  # USD per respiratory case
            health_economic_impact = health_cases * cost_per_case

            severity = 'high' if forest_loss > 5 else 'medium'

            indicators.append(SocioeconomicIndicator(
                name="Air Quality Health Impact",
                current_value=100 - air_quality_decline,  # Air quality index
                baseline_value=100,
                change_percentage=-air_quality_decline,
                impact_severity=severity,
                affected_population=health_cases,
                economic_impact_usd=health_economic_impact
            ))

        return indicators

    def _calculate_economic_impact(self, region: str, config: Dict,
                                 env_changes: Dict, change_results: Dict) -> List[SocioeconomicIndicator]:
        """Calculate overall economic impacts."""
        indicators = []

        # GDP impact from environmental changes
        total_economic_impact = 0

        # Sum up sector-specific impacts
        if 'ndvi_annual_change_pct' in env_changes:
            # Primary sector impact (agriculture, forestry)
            primary_sector_share = 0.1  # Estimate
            ndvi_impact = env_changes['ndvi_annual_change_pct'] * 1.5  # Multiplier effect
            primary_impact = config['gdp_per_capita'] * config['population'] * primary_sector_share * ndvi_impact / 100
            total_economic_impact += primary_impact

        # Climate adaptation costs
        vulnerability = config.get('climate_vulnerability', 0.5)
        adaptation_cost_pct = vulnerability * 2  # 2% of GDP for high vulnerability regions
        gdp_total = config['gdp_per_capita'] * config['population']
        adaptation_costs = gdp_total * adaptation_cost_pct / 100

        # Assume governments already invest a baseline share of GDP in adaptation
        baseline_adaptation_pct = config.get('baseline_adaptation_spending_pct', 0.5)
        baseline_adaptation_costs = gdp_total * baseline_adaptation_pct / 100

        if baseline_adaptation_costs > 0:
            adaptation_change_pct = ((adaptation_costs - baseline_adaptation_costs) /
                                     baseline_adaptation_costs * 100)
        else:
            baseline_adaptation_costs = adaptation_costs
            adaptation_change_pct = 0.0

        # Overall economic resilience
        gdp_change_pct = total_economic_impact / (config['gdp_per_capita'] * config['population']) * 100

        severity = 'critical' if abs(gdp_change_pct) > 2 else 'high' if abs(gdp_change_pct) > 1 else 'medium'

        adaptation_severity = (
            'critical' if abs(adaptation_change_pct) > 75
            else 'high' if abs(adaptation_change_pct) > 40
            else 'medium'
        )

        indicators.extend([
            SocioeconomicIndicator(
                name="GDP Impact",
                current_value=config['gdp_per_capita'] * (1 + gdp_change_pct/100),
                baseline_value=config['gdp_per_capita'],
                change_percentage=gdp_change_pct,
                impact_severity=severity,
                affected_population=config['population'],
                economic_impact_usd=total_economic_impact
            ),
            SocioeconomicIndicator(
                name="Climate Adaptation Costs",
                current_value=adaptation_costs,
                baseline_value=baseline_adaptation_costs,
                change_percentage=adaptation_change_pct,
                impact_severity=adaptation_severity,
                affected_population=config['population'],
                economic_impact_usd=adaptation_costs
            )
        ])

        return indicators

    def _calculate_climate_vulnerability_index(self, config: Dict, env_changes: Dict) -> float:
        """Calculate overall climate vulnerability index for the region."""
        base_vulnerability = config.get('climate_vulnerability', 0.5)

        # Adjust based on environmental changes
        vulnerability_factors = []

        if 'forest_loss_rate' in env_changes:
            forest_factor = min(env_changes['forest_loss_rate'] / 10, 0.3)  # Max 30% increase
            vulnerability_factors.append(forest_factor)

        if 'water_change_rate' in env_changes:
            water_factor = min(abs(env_changes['water_change_rate']) / 20, 0.2)  # Max 20% increase
            vulnerability_factors.append(water_factor)

        if 'urbanization_rate' in env_changes:
            urban_factor = min(env_changes['urbanization_rate'] / 15, 0.1)  # Max 10% increase
            vulnerability_factors.append(urban_factor)

        # Add factors to base vulnerability
        additional_vulnerability = sum(vulnerability_factors)
        total_vulnerability = min(base_vulnerability + additional_vulnerability, 1.0)

        return total_vulnerability

    def _generate_recommendations(self, indicators: List[SocioeconomicIndicator],
                                env_changes: Dict, config: Dict) -> List[str]:
        """Generate policy recommendations based on impact analysis."""
        recommendations = []

        # Forest conservation recommendations
        if any(ind.name == "Forest-dependent Livelihoods" and ind.impact_severity in ['high', 'critical']
               for ind in indicators):
            recommendations.extend([
                "Implement immediate forest protection measures and sustainable logging quotas",
                "Develop alternative livelihood programs for forest-dependent communities",
                "Establish payment for ecosystem services programs"
            ])

        # Agricultural adaptation recommendations
        if any(ind.name == "Agricultural Productivity" and ind.impact_severity in ['medium', 'high', 'critical']
               for ind in indicators):
            recommendations.extend([
                "Promote climate-resilient crop varieties and farming practices",
                "Invest in irrigation infrastructure and water conservation",
                "Provide agricultural insurance and financial support to farmers"
            ])

        # Urban planning recommendations
        if any(ind.name == "Urban Infrastructure Pressure" and ind.impact_severity in ['high', 'critical']
               for ind in indicators):
            recommendations.extend([
                "Develop sustainable urban planning strategies",
                "Invest in green infrastructure and public transportation",
                "Implement affordable housing policies"
            ])

        # Water management recommendations
        if any(ind.name == "Water Resource Availability" and ind.impact_severity in ['high', 'critical']
               for ind in indicators):
            recommendations.extend([
                "Implement water conservation and efficiency programs",
                "Develop alternative water sources and storage capacity",
                "Establish water pricing mechanisms to encourage conservation"
            ])

        # Health protection recommendations
        if any(ind.name == "Air Quality Health Impact" for ind in indicators):
            recommendations.extend([
                "Strengthen air quality monitoring and public health surveillance",
                "Develop early warning systems for environmental health risks",
                "Invest in healthcare infrastructure for climate-related diseases"
            ])

        return recommendations

    def _identify_priority_actions(self, indicators: List[SocioeconomicIndicator],
                                 vulnerability: float) -> List[str]:
        """Identify immediate priority actions based on severity and vulnerability."""
        priority_actions = []

        # Get critical and high severity indicators
        critical_indicators = [ind for ind in indicators if ind.impact_severity == 'critical']
        high_indicators = [ind for ind in indicators if ind.impact_severity == 'high']

        # Emergency actions for critical impacts
        if critical_indicators:
            priority_actions.append(" EMERGENCY: Declare climate emergency and mobilize emergency response resources")

        # Economic impacts
        economic_indicators = [ind for ind in indicators if 'GDP' in ind.name or 'Economic' in ind.name]
        if any(ind.impact_severity in ['high', 'critical'] for ind in economic_indicators):
            priority_actions.append(" URGENT: Establish emergency economic support fund for affected communities")

        # Population displacement risk
        high_impact_population = sum(ind.affected_population or 0 for ind in critical_indicators + high_indicators)
        if high_impact_population > 100000:
            priority_actions.append(" URGENT: Prepare population relocation and support programs")

        # Vulnerability-based actions
        if vulnerability > 0.8:
            priority_actions.append(" HIGH PRIORITY: Implement comprehensive climate adaptation strategy")

        # Default actions if no critical issues
        if not priority_actions:
            priority_actions.extend([
                " Monitor environmental indicators and socioeconomic trends closely",
                " Develop proactive climate adaptation and mitigation strategies",
                "🤝 Strengthen community resilience and social safety nets"
            ])

        return priority_actions

    def create_impact_summary_report(self, assessment: RegionalImpactAssessment) -> str:
        """Create a comprehensive summary report of the impact assessment."""
        report = f"""
# Socioeconomic Impact Assessment: {assessment.region.title()}

## Executive Summary
- **Region**: {assessment.region.title()}
- **Population**: {assessment.total_population:,}
- **GDP per Capita**: ${assessment.gdp_per_capita:,}
- **Poverty Rate**: {assessment.poverty_rate:.1%}
- **Climate Vulnerability Index**: {assessment.climate_vulnerability_index:.2f}/1.0

## Key Impact Indicators

"""
        # Sort indicators by severity
        severity_order = {'critical': 0, 'high': 1, 'medium': 2, 'low': 3}
        sorted_indicators = sorted(assessment.indicators,
                                 key=lambda x: severity_order.get(x.impact_severity, 4))

        for indicator in sorted_indicators:
            report += f"### {indicator.name}\n"
            report += f"- **Severity**: {indicator.impact_severity.upper()}\n"
            report += f"- **Change**: {indicator.change_percentage:+.2f}%\n"
            if indicator.affected_population:
                report += f"- **Affected Population**: {indicator.affected_population:,}\n"
            if indicator.economic_impact_usd:
                report += f"- **Economic Impact**: ${indicator.economic_impact_usd:,.0f}\n"
            report += "\n"

        report += "## Priority Actions\n\n"
        for i, action in enumerate(assessment.priority_actions, 1):
            report += f"{i}. {action}\n"

        report += "\n## Recommendations\n\n"
        for i, rec in enumerate(assessment.recommendations, 1):
            report += f"{i}. {rec}\n"

        return report

def main():
    """Demonstrate the socioeconomic impact analysis."""
    print(" Climate Impact Predictor - Socioeconomic Analysis")
    print("=" * 60)

    analyzer = SocioeconomicAnalyzer()

    # Test regions
    regions = ['amazon']  # Start with Amazon for demonstration

    for region in regions:
        try:
            print(f"\n Analyzing socioeconomic impacts for {region}")

            # Load environmental data (would come from preprocessing pipeline)
            processed_dir = Path("data/processed") / region
            if not processed_dir.exists():
                print(f"  No processed data found for {region}. Creating demo analysis.")

                # Create demo environmental changes
                demo_env_changes = {
                    'ndvi_annual_change_pct': -3.5,  # 3.5% vegetation decline
                    'ndbi_annual_change_pct': 2.1,   # 2.1% urban expansion
                    'mndwi_annual_change_pct': -1.8, # 1.8% water loss
                    'forest_loss_rate': 3.5,
                    'urbanization_rate': 2.1,
                    'water_change_rate': -1.8
                }

                assessment = analyzer.analyze_regional_impacts(
                    region,
                    {},
                    {},
                    precomputed_env_changes=demo_env_changes
                )

            else:
                # Load actual processed data
                env_data = {}
                for index in ['ndvi', 'ndbi', 'mndwi']:
                    file_path = processed_dir / f"{index}_processed.nc"
                    if file_path.exists():
                        env_data[index] = xr.open_dataarray(file_path)

                assessment = analyzer.analyze_regional_impacts(region, env_data, {})

            # Display results
            print(f"   Analysis completed!")
            print(f"      {len(assessment.indicators)} impact indicators calculated")
            print(f"      {len(assessment.priority_actions)} priority actions identified")
            print(f"      {len(assessment.recommendations)} recommendations generated")
            print(f"      Climate Vulnerability Index: {assessment.climate_vulnerability_index:.2f}")

            # Show top indicators by severity
            critical_indicators = [ind for ind in assessment.indicators if ind.impact_severity == 'critical']
            high_indicators = [ind for ind in assessment.indicators if ind.impact_severity == 'high']

            if critical_indicators:
                print(f"   Critical Impact Indicators:")
                for ind in critical_indicators:
                    print(f"     • {ind.name}: {ind.change_percentage:+.1f}% change")

            if high_indicators:
                print(f"    High Impact Indicators:")
                for ind in high_indicators:
                    print(f"     • {ind.name}: {ind.change_percentage:+.1f}% change")

            # Generate and save report
            report = analyzer.create_impact_summary_report(assessment)
            report_file = Path("results/reports") / f"{region}_socioeconomic_impact_report.md"
            report_file.parent.mkdir(parents=True, exist_ok=True)

            with open(report_file, 'w') as f:
                f.write(report)

            print(f"   Report saved to {report_file}")

        except Exception as e:
            print(f" Error analyzing {region}: {e}")

    print(f"\n Socioeconomic analysis completed! Next steps:")
    print("  1. Review impact assessment reports")
    print("  2. Generate comprehensive project documentation")
    print("  3. Present findings and recommendations")

if __name__ == "__main__":
    main()
