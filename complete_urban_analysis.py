#!/usr/bin/env python3
"""
🏙️ SmartCity AI - Urban Intelligence & Infrastructure Optimization
AI-powered city planning, traffic optimization, and resource management
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Advanced Urban Analytics Libraries
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split, TimeSeriesSplit
import xgboost as xgb
from scipy import stats
from scipy.spatial import distance
import networkx as nx
from sklearn.manifold import TSNE

# Advanced Visualization
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import folium
from folium import plugins

class AdvancedUrbanIntelligence:
    """
    🏙️ Advanced Urban Intelligence Engine
    Features:
    - Traffic Flow Optimization
    - Energy Consumption Forecasting
    - Public Service Allocation
    - Urban Planning Simulation
    - Environmental Impact Analysis
    - Smart Infrastructure Management
    - Emergency Response Optimization
    - Citizen Mobility Patterns
    """
    
    def __init__(self):
        self.city_data = None
        self.traffic_data = None
        self.energy_data = None
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}
        self.visualizations = {}
        
        # City parameters
        self.districts = ['Downtown', 'Residential', 'Commercial', 'Industrial', 'Suburban']
        self.land_use_types = ['Residential', 'Commercial', 'Industrial', 'Green Space', 'Mixed Use']
        
    def generate_synthetic_city_data(self, n_locations=500, time_period=365):
        """
        Generate sophisticated synthetic urban data
        """
        print("🎲 Generating advanced synthetic city data...")
        
        np.random.seed(42)
        
        # Generate urban locations
        locations = []
        for i in range(n_locations):
            location = {
                'location_id': f'LOC_{i:04d}',
                'latitude': np.random.uniform(40.6, 40.9),
                'longitude': np.random.uniform(-74.1, -73.8),
                'district': np.random.choice(self.districts),
                'land_use': np.random.choice(self.land_use_types),
                'population_density': np.random.lognormal(8, 1.2),
                'building_height': np.random.exponential(10),
                'road_density': np.random.beta(2, 2),
                'public_transit_access': np.random.beta(3, 2),
                'green_space_ratio': np.random.beta(2, 3),
                'median_income': np.random.lognormal(10.5, 0.5),
                'employment_rate': np.random.beta(8, 2)
            }
            locations.append(location)
        
        locations_df = pd.DataFrame(locations)
        
        # Generate time series data
        dates = [datetime(2023, 1, 1) + timedelta(days=i) for i in range(time_period)]
        
        urban_records = []
        
        for location in locations:
            base_traffic = self._get_base_traffic(location['district'], location['land_use'])
            base_energy = self._get_base_energy(location['land_use'], location['building_height'])
            
            for date in dates:
                # Traffic patterns with daily and weekly seasonality
                day_of_week = date.weekday()
                hour_of_day = np.random.randint(0, 24)  # Simulate different hours
                
                traffic_flow = (
                    base_traffic *
                    self._daily_pattern(hour_of_day, location['district']) *
                    self._weekly_pattern(day_of_week, location['land_use']) *
                    (1 + np.random.normal(0, 0.2))
                )
                
                # Energy consumption
                energy_usage = (
                    base_energy *
                    self._seasonal_pattern(date.month) *
                    self._temperature_effect(date.month) *
                    (1 + np.random.normal(0, 0.15))
                )
                
                # Environmental factors
                air_quality = self._calculate_air_quality(traffic_flow, location['green_space_ratio'])
                noise_pollution = self._calculate_noise_pollution(traffic_flow, location['land_use'])
                
                # Public service usage
                public_service_demand = self._calculate_service_demand(
                    location['population_density'], 
                    location['median_income'],
                    day_of_week
                )
                
                # Mobility patterns
                pedestrian_flow = self._calculate_pedestrian_flow(
                    traffic_flow, 
                    location['public_transit_access'],
                    hour_of_day
                )
                
                record = {
                    'location_id': location['location_id'],
                    'date': date,
                    'day_of_week': day_of_week,
                    'hour_of_day': hour_of_day,
                    'month': date.month,
                    'traffic_flow': max(0, traffic_flow),
                    'energy_consumption': max(0, energy_usage),
                    'air_quality_index': air_quality,
                    'noise_level': noise_pollution,
                    'public_service_demand': public_service_demand,
                    'pedestrian_flow': pedestrian_flow,
                    'temperature': self._generate_temperature(date.month, hour_of_day),
                    'precipitation': np.random.exponential(0.5),
                    'special_event': np.random.binomial(1, 0.02)  # 2% chance of special event
                }
                urban_records.append(record)
        
        self.city_data = pd.merge(
            locations_df, 
            pd.DataFrame(urban_records), 
            on='location_id'
        )
        
        # Add urban correlations
        self._enhance_urban_realism()
        
        print(f"✅ Generated {len(self.city_data)} urban records across {n_locations} locations")
        return self.city_data
    
    def _get_base_traffic(self, district, land_use):
        """Calculate base traffic flow based on urban characteristics"""
        district_weights = {
            'Downtown': 1.5, 'Commercial': 1.3, 'Industrial': 1.1, 
            'Residential': 0.8, 'Suburban': 0.6
        }
        land_use_weights = {
            'Commercial': 1.4, 'Industrial': 1.2, 'Mixed Use': 1.1,
            'Residential': 0.9, 'Green Space': 0.4
        }
        return 1000 * district_weights[district] * land_use_weights[land_use]
    
    def _get_base_energy(self, land_use, building_height):
        """Calculate base energy consumption"""
        land_use_energy = {
            'Industrial': 1.5, 'Commercial': 1.3, 'Mixed Use': 1.1,
            'Residential': 0.8, 'Green Space': 0.2
        }
        height_factor = 1 + (building_height / 50) * 0.5
        return 500 * land_use_energy[land_use] * height_factor
    
    def _daily_pattern(self, hour, district):
        """Daily traffic pattern based on hour and district"""
        if district in ['Downtown', 'Commercial']:
            # Business district pattern
            if 7 <= hour <= 9: return 1.8  # Morning peak
            elif 16 <= hour <= 18: return 2.0  # Evening peak
            elif 12 <= hour <= 14: return 1.3  # Lunch time
            else: return 0.7
        else:
            # Residential/other pattern
            if 7 <= hour <= 9: return 1.5
            elif 16 <= hour <= 18: return 1.6
            else: return 0.8
    
    def _weekly_pattern(self, day, land_use):
        """Weekly pattern based on day and land use"""
        if land_use == 'Commercial':
            return 1.2 if day < 5 else 0.8  # Higher on weekdays
        elif land_use == 'Residential':
            return 0.9 if day < 5 else 1.3  # Higher on weekends
        else:
            return 1.0
    
    def _seasonal_pattern(self, month):
        """Seasonal energy consumption pattern"""
        # Higher in winter and summer due to heating/cooling
        if month in [12, 1, 2]: return 1.3  # Winter
        elif month in [6, 7, 8]: return 1.4  # Summer
        else: return 1.0
    
    def _temperature_effect(self, month):
        """Temperature effect on energy usage"""
        base_temp = 15 + 10 * np.sin(2 * np.pi * (month - 6) / 12)
        # More energy used when temperature deviates from comfort zone (18-24°C)
        temp_deviation = min(abs(base_temp - 18), abs(base_temp - 24))
        return 1 + temp_deviation * 0.05
    
    def _calculate_air_quality(self, traffic_flow, green_ratio):
        """Calculate air quality index"""
        traffic_effect = traffic_flow / 1000 * 0.8
        green_effect = green_ratio * 0.6
        base_quality = 50 + np.random.normal(0, 10)
        return max(0, min(100, base_quality - traffic_effect + green_effect))
    
    def _calculate_noise_pollution(self, traffic_flow, land_use):
        """Calculate noise pollution level"""
        base_noise = traffic_flow / 500
        if land_use == 'Industrial': base_noise *= 1.3
        elif land_use == 'Green Space': base_noise *= 0.6
        return base_noise + np.random.normal(0, 0.5)
    
    def _calculate_service_demand(self, population_density, income, day_of_week):
        """Calculate public service demand"""
        base_demand = population_density * 0.1
        income_effect = (1 - income / income.max()) * 0.5  # Higher demand in lower income areas
        day_effect = 1.2 if day_of_week < 5 else 0.8  # Higher on weekdays
        return base_demand * (1 + income_effect) * day_effect
    
    def _calculate_pedestrian_flow(self, traffic_flow, transit_access, hour):
        """Calculate pedestrian flow"""
        # Inverse relationship with traffic, positive with transit access
        base_flow = 1000 - traffic_flow * 0.5 + transit_access * 500
        hour_effect = 1.5 if (7 <= hour <= 9) or (16 <= hour <= 18) else 1.0
        return max(0, base_flow * hour_effect)
    
    def _generate_temperature(self, month, hour):
        """Generate realistic temperature data"""
        base_temp = 15 + 10 * np.sin(2 * np.pi * (month - 6) / 12)
        daily_variation = 8 * np.sin(2 * np.pi * (hour - 6) / 24)
        return base_temp + daily_variation + np.random.normal(0, 2)
    
    def _enhance_urban_realism(self):
        """Add realistic urban correlations and patterns"""
        # Traffic affects air quality more in dense areas
        dense_areas = self.city_data['population_density'] > self.city_data['population_density'].median()
        self.city_data.loc[dense_areas, 'air_quality_index'] *= 0.9
        
        # Energy consumption higher in extreme temperatures
        extreme_temp = (self.city_data['temperature'] < 5) | (self.city_data['temperature'] > 30)
        self.city_data.loc[extreme_temp, 'energy_consumption'] *= 1.3
    
    def traffic_optimization_analysis(self):
        """
        Advanced traffic flow optimization using ML
        """
        print("\n🚗 Performing traffic optimization analysis...")
        
        # Features for traffic prediction
        traffic_features = [
            'population_density', 'road_density', 'public_transit_access',
            'land_use', 'district', 'day_of_week', 'hour_of_day', 'month',
            'temperature', 'precipitation', 'special_event'
        ]
        
        X = self.city_data[traffic_features].copy()
        X = pd.get_dummies(X, columns=['land_use', 'district'])
        y = self.city_data['traffic_flow']
        
        # Time series cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        
        models = {
            'RandomForest': RandomForestRegressor(n_estimators=100, random_state=42),
            'XGBoost': xgb.XGBRegressor(random_state=42),
            'GradientBoosting': GradientBoostingRegressor(random_state=42)
        }
        
        cv_scores = {}
        feature_importances = {}
        
        for name, model in models.items():
            scores = []
            for train_idx, test_idx in tscv.split(X):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
                
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                scores.append(r2_score(y_test, y_pred))
            
            cv_scores[name] = np.mean(scores)
            feature_importances[name] = dict(zip(X.columns, model.feature_importances_))
        
        best_model_name = max(cv_scores, key=cv_scores.get)
        
        # Traffic congestion identification
        self.city_data['traffic_congestion'] = (
            self.city_data['traffic_flow'] > 
            self.city_data['traffic_flow'].quantile(0.8)
        ).astype(int)
        
        # Optimize traffic signals (simulated)
        optimization_recommendations = self._optimize_traffic_signals()
        
        traffic_analysis = {
            'prediction_performance': cv_scores,
            'best_model': best_model_name,
            'top_traffic_factors': sorted(
                feature_importances[best_model_name].items(),
                key=lambda x: x[1], reverse=True
            )[:5],
            'congestion_hotspots': self.city_data[
                self.city_data['traffic_congestion'] == 1
            ][['location_id', 'latitude', 'longitude', 'traffic_flow']].to_dict('records'),
            'optimization_recommendations': optimization_recommendations
        }
        
        self.results['traffic_analysis'] = traffic_analysis
        print(f"✅ Traffic optimization analysis completed - Best R²: {cv_scores[best_model_name]:.3f}")
        return traffic_analysis
    
    def _optimize_traffic_signals(self):
        """Generate traffic signal optimization recommendations"""
        congestion_data = self.city_data[self.city_data['traffic_congestion'] == 1]
        
        recommendations = []
        for district in self.districts:
            district_congestion = congestion_data[congestion_data['district'] == district]
            if len(district_congestion) > 0:
                peak_hours = district_congestion.groupby('hour_of_day')['traffic_flow'].mean()
                worst_hour = peak_hours.idxmax()
                
                recommendations.append({
                    'district': district,
                    'peak_hour': worst_hour,
                    'suggested_action': f"Extend green light duration by 30% during hour {worst_hour}",
                    'expected_improvement': "15-20% reduction in congestion"
                })
        
        return recommendations
    
    def energy_consumption_forecasting(self):
        """
        Advanced energy consumption forecasting and optimization
        """
        print("\n💡 Performing energy consumption forecasting...")
        
        # Energy prediction features
        energy_features = [
            'building_height', 'population_density', 'land_use', 'district',
            'temperature', 'month', 'day_of_week', 'hour_of_day'
        ]
        
        X_energy = self.city_data[energy_features].copy()
        X_energy = pd.get_dummies(X_energy, columns=['land_use', 'district'])
        y_energy = self.city_data['energy_consumption']
        
        # Train forecasting model
        X_train, X_test, y_train, y_test = train_test_split(
            X_energy, y_energy, test_size=0.2, random_state=42
        )
        
        energy_model = xgb.XGBRegressor(random_state=42)
        energy_model.fit(X_train, y_train)
        y_pred = energy_model.predict(X_test)
        
        # Energy efficiency scoring
        self.city_data['energy_efficiency'] = (
            self.city_data['energy_consumption'] / 
            self.city_data['population_density']
        )
        
        # Identify energy optimization opportunities
        inefficient_locations = self.city_data[
            self.city_data['energy_efficiency'] > 
            self.city_data['energy_efficiency'].quantile(0.8)
        ]
        
        energy_analysis = {
            'forecasting_accuracy': r2_score(y_test, y_pred),
            'mean_consumption': self.city_data['energy_consumption'].mean(),
            'energy_hotspots': inefficient_locations[
                ['location_id', 'district', 'land_use', 'energy_efficiency']
            ].to_dict('records'),
            'optimization_strategies': [
                "Implement smart lighting in high-consumption areas",
                "Promote energy-efficient building retrofits",
                "Optimize HVAC systems based on occupancy patterns",
                "Develop district heating/cooling systems"
            ]
        }
        
        self.results['energy_analysis'] = energy_analysis
        print("✅ Energy consumption forecasting completed")
        return energy_analysis
    
    def urban_clustering_analysis(self):
        """
        Advanced urban area clustering and typology identification
        """
        print("\n🏘️ Performing urban clustering analysis...")
        
        # Features for urban clustering
        clustering_features = [
            'population_density', 'building_height', 'road_density',
            'public_transit_access', 'green_space_ratio', 'median_income',
            'employment_rate', 'traffic_flow', 'energy_consumption'
        ]
        
        X_cluster = self.city_data[clustering_features].dropna()
        X_scaled = self.scaler.fit_transform(X_cluster)
        
        # K-means clustering
        kmeans = KMeans(n_clusters=6, random_state=42)
        cluster_labels = kmeans.fit_predict(X_scaled)
        
        # t-SNE for visualization
        tsne = TSNE(n_components=2, random_state=42)
        X_tsne = tsne.fit_transform(X_scaled)
        
        self.city_data['urban_cluster'] = cluster_labels
        self.city_data['tsne_1'] = X_tsne[:, 0]
        self.city_data['tsne_2'] = X_tsne[:, 1]
        
        # Analyze cluster characteristics
        cluster_profiles = {}
        for cluster_id in range(6):
            cluster_data = self.city_data[self.city_data['urban_cluster'] == cluster_id]
            
            profile = {
                'size': len(cluster_data),
                'avg_population_density': cluster_data['population_density'].mean(),
                'avg_income': cluster_data['median_income'].mean(),
                'avg_traffic': cluster_data['traffic_flow'].mean(),
                'dominant_land_use': cluster_data['land_use'].mode().iloc[0],
                'transit_access': cluster_data['public_transit_access'].mean()
            }
            
            # Assign urban typology
            if profile['avg_population_density'] > 1000 and profile['avg_traffic'] > 1500:
                typology = "Urban Core"
            elif profile['avg_income'] > 30000 and profile['green_space_ratio'] > 0.3:
                typology = "Affluent Suburban"
            elif profile['avg_traffic'] < 800 and profile['employment_rate'] < 0.7:
                typology = "Developing Area"
            elif profile['public_transit_access'] > 0.7:
                typology = "Transit-Oriented"
            else:
                typology = "Mixed-Use"
            
            cluster_profiles[typology] = profile
        
        clustering_analysis = {
            'clusters_identified': len(cluster_profiles),
            'cluster_profiles': cluster_profiles,
            'silhouette_score': silhouette_score(X_scaled, cluster_labels),
            'urban_typologies': list(cluster_profiles.keys())
        }
        
        self.results['urban_clustering'] = clustering_analysis
        print(f"✅ Urban clustering completed - {len(cluster_profiles)} distinct urban typologies identified")
        return clustering_analysis
    
    def public_service_allocation(self):
        """
        Optimize public service allocation based on demand patterns
        """
        print("\n🏥 Analyzing public service allocation...")
        
        # Service demand analysis
        service_demand_by_district = self.city_data.groupby('district').agg({
            'public_service_demand': ['mean', 'sum'],
            'population_density': 'mean',
            'median_income': 'mean'
        }).round(2)
        
        # Current service capacity (simulated)
        current_capacity = {
            'Downtown': 1200, 'Residential': 800, 'Commercial': 600,
            'Industrial': 400, 'Suburban': 700
        }
        
        # Calculate service gaps
        service_gaps = {}
        for district in self.districts:
            district_demand = service_demand_by_district.loc[district, ('public_service_demand', 'sum')]
            gap = district_demand - current_capacity[district]
            service_gaps[district] = {
                'current_demand': district_demand,
                'current_capacity': current_capacity[district],
                'service_gap': gap,
                'coverage_ratio': current_capacity[district] / district_demand if district_demand > 0 else 1
            }
        
        # Optimization recommendations
        allocation_recommendations = []
        for district, gap_data in service_gaps.items():
            if gap_data['service_gap'] > 0:
                allocation_recommendations.append({
                    'district': district,
                    'additional_capacity_needed': gap_data['service_gap'],
                    'priority_level': 'High' if gap_data['coverage_ratio'] < 0.7 else 'Medium',
                    'recommended_action': f"Add {gap_data['service_gap']:.0f} service units"
                })
        
        service_analysis = {
            'current_allocation': current_capacity,
            'demand_analysis': service_demand_by_district.to_dict(),
            'service_gaps': service_gaps,
            'optimization_recommendations': allocation_recommendations,
            'equity_metrics': {
                'gini_coefficient': self._calculate_gini_coefficient(service_gaps),
                'max_min_ratio': max([g['coverage_ratio'] for g in service_gaps.values()]) / 
                                min([g['coverage_ratio'] for g in service_gaps.values()])
            }
        }
        
        self.results['service_allocation'] = service_analysis
        print("✅ Public service allocation analysis completed")
        return service_analysis
    
    def _calculate_gini_coefficient(self, service_gaps):
        """Calculate Gini coefficient for service distribution equality"""
        coverage_ratios = [data['coverage_ratio'] for data in service_gaps.values()]
        sorted_ratios = np.sort(coverage_ratios)
        n = len(sorted_ratios)
        index = np.arange(1, n + 1)
        return (np.sum((2 * index - n - 1) * sorted_ratios)) / (n * np.sum(sorted_ratios))
    
    def environmental_impact_assessment(self):
        """
        Comprehensive environmental impact assessment
        """
        print("\n🌳 Performing environmental impact assessment...")
        
        # Environmental metrics
        environmental_data = self.city_data.groupby('district').agg({
            'air_quality_index': 'mean',
            'noise_level': 'mean',
            'green_space_ratio': 'mean',
            'traffic_flow': 'mean',
            'energy_consumption': 'mean'
        }).round(2)
        
        # Calculate environmental scores
        environmental_data['air_quality_score'] = environmental_data['air_quality_index'] / 100
        environmental_data['noise_score'] = 1 - (environmental_data['noise_level'] / environmental_data['noise_level'].max())
        environmental_data['green_score'] = environmental_data['green_space_ratio']
        
        # Composite environmental index
        environmental_data['composite_environmental_index'] = (
            environmental_data['air_quality_score'] * 0.4 +
            environmental_data['noise_score'] * 0.3 +
            environmental_data['green_score'] * 0.3
        )
        
        # Identify environmental hotspots
        environmental_hotspots = self.city_data[
            (self.city_data['air_quality_index'] < 30) | 
            (self.city_data['noise_level'] > self.city_data['noise_level'].quantile(0.8))
        ]
        
        environmental_analysis = {
            'district_environmental_scores': environmental_data['composite_environmental_index'].to_dict(),
            'environmental_hotspots': environmental_hotspots[
                ['location_id', 'district', 'air_quality_index', 'noise_level']
            ].to_dict('records'),
            'improvement_recommendations': [
                "Increase green spaces in low-scoring districts",
                "Implement traffic calming measures in high-noise areas",
                "Promote electric vehicle infrastructure",
                "Develop urban forestation programs"
            ],
            'sustainability_metrics': {
                'avg_air_quality': self.city_data['air_quality_index'].mean(),
                'avg_green_space': self.city_data['green_space_ratio'].mean(),
                'carbon_footprint_estimate': self.city_data['energy_consumption'].sum() * 0.0005  # tons CO2
            }
        }
        
        self.results['environmental_assessment'] = environmental_analysis
        print("✅ Environmental impact assessment completed")
        return environmental_analysis
    
    def create_urban_visualizations(self):
        """
        Create advanced urban intelligence visualizations
        """
        print("\n📊 Creating advanced urban visualizations...")
        
        # 1. Traffic Flow Heatmap
        fig_traffic = px.density_mapbox(
            self.city_data, 
            lat='latitude', 
            lon='longitude', 
            z='traffic_flow',
            radius=10,
            center=dict(lat=40.75, lon=-73.98),
            zoom=10,
            mapbox_style="open-street-map",
            title="Traffic Flow Heatmap"
        )
        
        # 2. Urban Clustering Visualization
        fig_clusters = px.scatter(
            self.city_data, 
            x='tsne_1', 
            y='tsne_2', 
            color='urban_cluster',
            hover_data=['district', 'land_use', 'population_density'],
            title="Urban Area Clustering (t-SNE Projection)"
        )
        
        # 3. Environmental Quality by District
        env_data = self.city_data.groupby('district').agg({
            'air_quality_index': 'mean',
            'noise_level': 'mean',
            'green_space_ratio': 'mean'
        }).reset_index()
        
        fig_environmental = go.Figure()
        fig_environmental.add_trace(go.Bar(name='Air Quality', x=env_data['district'], y=env_data['air_quality_index']))
        fig_environmental.add_trace(go.Bar(name='Green Space', x=env_data['district'], y=env_data['green_space_ratio'] * 100))
        fig_environmental.update_layout(title="Environmental Metrics by District", barmode='group')
        
        # 4. Energy Consumption Patterns
        energy_patterns = self.city_data.groupby(['district', 'land_use'])['energy_consumption'].mean().reset_index()
        fig_energy = px.sunburst(
            energy_patterns, 
            path=['district', 'land_use'], 
            values='energy_consumption',
            title="Energy Consumption Distribution"
        )
        
        self.visualizations = {
            'traffic_heatmap': fig_traffic,
            'urban_clusters': fig_clusters,
            'environmental_metrics': fig_environmental,
            'energy_consumption': fig_energy
        }
        
        print("✅ Advanced urban visualizations created")
        return self.visualizations
    
    def generate_urban_insights(self):
        """
        Generate comprehensive urban intelligence insights
        """
        print("\n📈 Generating urban intelligence insights...")
        
        insights = {
            'urban_planning_insights': [],
            'infrastructure_recommendations': [],
            'sustainability_strategies': [],
            'smart_city_initiatives': [],
            'policy_recommendations': []
        }
        
        # Urban planning insights
        if 'urban_clustering' in self.results:
            cluster_analysis = self.results['urban_clustering']
            insights['urban_planning_insights'].extend([
                f"🏘️ Urban typologies identified: {', '.join(cluster_analysis['urban_typologies'])}",
                f"📊 Cluster quality score: {cluster_analysis['silhouette_score']:.3f}",
                f"🎯 Most common urban type: {max(cluster_analysis['cluster_profiles'].items(), key=lambda x: x[1]['size'])[0]}"
            ])
        
        # Infrastructure recommendations
        if 'traffic_analysis' in self.results:
            traffic_data = self.results['traffic_analysis']
            insights['infrastructure_recommendations'].extend([
                f"🚗 Traffic prediction accuracy: {traffic_data['prediction_performance'][traffic_data['best_model']]:.3f}",
                f"📍 Congestion hotspots identified: {len(traffic_data['congestion_hotspots'])}",
                f"🎯 Top traffic factor: {traffic_data['top_traffic_factors'][0][0]}"
            ])
        
        # Sustainability strategies
        if 'environmental_assessment' in self.results:
            env_data = self.results['environmental_assessment']
            best_district = max(env_data['district_environmental_scores'].items(), key=lambda x: x[1])
            insights['sustainability_strategies'].extend([
                f"🌱 Best environmental district: {best_district[0]} (score: {best_district[1]:.3f})",
                f"🏭 Estimated carbon footprint: {env_data['sustainability_metrics']['carbon_footprint_estimate']:.1f} tons CO2",
                f"🌳 Average green space ratio: {env_data['sustainability_metrics']['avg_green_space']:.2f}"
            ])
        
        # Smart city initiatives
        insights['smart_city_initiatives'].extend([
            "🤖 Implement AI-powered traffic management system",
            "💡 Deploy smart energy grids with real-time monitoring",
            "📱 Develop citizen engagement mobile application",
            "🚌 Optimize public transit routes using mobility data",
            "🌿 Create green infrastructure investment plan"
        ])
        
        # Policy recommendations
        insights['policy_recommendations'].extend([
            "🎯 Prioritize infrastructure investments in high-growth areas",
            "🏗️ Implement mixed-use zoning to reduce commuting",
            "🚶 Develop pedestrian-friendly urban design guidelines",
            "🌳 Mandate green space requirements in new developments",
            "⚡ Promote renewable energy adoption through incentives"
        ])
        
        self.results['urban_insights'] = insights
        
        print("✅ Comprehensive urban intelligence insights generated")
        return insights
    
    def save_urban_analysis(self):
        """
        Save all urban analysis results and visualizations
        """
        print("\n💾 Saving urban analysis results...")
        
        # Save city data
        self.city_data.to_csv('sample_data/city_datasets/comprehensive_urban_data.csv', index=False)
        
        # Save analysis results
        results_summary = {
            'analysis_timestamp': datetime.now().isoformat(),
            'locations_analyzed': len(self.city_data['location_id'].unique()),
            'time_period_covered': f"{self.city_data['date'].min()} to {self.city_data['date'].max()}",
            'key_urban_metrics': {
                'average_traffic_flow': self.city_data['traffic_flow'].mean(),
                'average_energy_consumption': self.city_data['energy_consumption'].mean(),
                'average_air_quality': self.city_data['air_quality_index'].mean(),
                'urban_typologies_identified': len(self.results['urban_clustering']['urban_typologies'])
            },
            'urban_insights': self.results.get('urban_insights', {})
        }
        
        import json
        with open('sample_data/analysis_results/urban_analysis_summary.json', 'w') as f:
            json.dump(results_summary, f, indent=2, default=str)
        
        # Save visualizations as HTML
        for viz_name, fig in self.visualizations.items():
            fig.write_html(f'sample_data/analysis_results/{viz_name}_visualization.html')
        
        print("✅ All urban analysis results saved")
    
    def run_complete_urban_analysis(self):
        """
        Run the complete advanced urban intelligence pipeline
        """
        print("🏙️ STARTING ADVANCED URBAN INTELLIGENCE PIPELINE")
        print("=" * 60)
        
        # Step 1: Generate urban data
        self.generate_synthetic_city_data(300, 180)  # 300 locations, 180 days
        
        # Step 2: Traffic optimization
        self.traffic_optimization_analysis()
        
        # Step 3: Energy forecasting
        self.energy_consumption_forecasting()
        
        # Step 4: Urban clustering
        self.urban_clustering_analysis()
        
        # Step 5: Service allocation
        self.public_service_allocation()
        
        # Step 6: Environmental assessment
        self.environmental_impact_assessment()
        
        # Step 7: Visualizations
        self.create_urban_visualizations()
        
        # Step 8: Urban insights
        insights = self.generate_urban_insights()
        
        # Step 9: Save results
        self.save_urban_analysis()
        
        print("\n🎉 URBAN INTELLIGENCE PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 50)
        
        # Print key urban insights
        print("\n📊 KEY URBAN FINDINGS:")
        print("-" * 25)
        for finding in insights['urban_planning_insights'][:2]:
            print(f"• {finding}")
        
        print("\n🎯 SMART CITY INITIATIVES:")
        print("-" * 25)
        for initiative in insights['smart_city_initiatives'][:3]:
            print(f"• {initiative}")
        
        return self.results

def main():
    """
    Main function to demonstrate the advanced urban intelligence engine
    """
    # Initialize the urban intelligence engine
    urban_engine = AdvancedUrbanIntelligence()
    
    # Run complete urban analysis
    results = urban_engine.run_complete_urban_analysis()
    
    print(f"\n📁 Urban analysis results saved in 'sample_data/' directory")
    print("🔍 Open the HTML files in your browser to view interactive urban dashboards")

if __name__ == "__main__":
    main()
