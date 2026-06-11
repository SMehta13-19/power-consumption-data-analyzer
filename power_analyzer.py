import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class PowerConsumptionAnalyzer:
    
    def __init__(self, data=None):
        self.data = data
        self.scaler = StandardScaler()
        
    def load_csv(self, filepath, timestamp_col='timestamp', power_col='power_consumption'):
        self.data = pd.read_csv(filepath)
        self.data[timestamp_col] = pd.to_datetime(self.data[timestamp_col])
        self.data.set_index(timestamp_col, inplace=True)
        self.data['power_consumption'] = self.data[power_col]
        return self
    
    def generate_sample_data(self, days=30, freq='1h'):
        dates = pd.date_range(start='2024-01-01', periods=days*24, freq=freq)
        
        hour_of_day = dates.hour
        base_pattern = 100 + 50 * np.sin(2 * np.pi * (hour_of_day - 6) / 24)
        
        day_of_week = dates.dayofweek
        weekly_pattern = 20 * np.sin(2 * np.pi * day_of_week / 7)
        
        noise = np.random.normal(0, 15, len(dates))
        trend = np.linspace(0, 30, len(dates))
        
        power_consumption = base_pattern + weekly_pattern + noise + trend
        power_consumption = np.maximum(power_consumption, 50)
        
        self.data = pd.DataFrame({
            'power_consumption': power_consumption
        }, index=dates)
        
        return self
    
    def basic_statistics(self):
        if self.data is None:
            print("No data available. Please load or generate data first.")
            return None
            
        stats_dict = {
            'mean': self.data['power_consumption'].mean(),
            'median': self.data['power_consumption'].median(),
            'std': self.data['power_consumption'].std(),
            'min': self.data['power_consumption'].min(),
            'max': self.data['power_consumption'].max(),
            'q1': self.data['power_consumption'].quantile(0.25),
            'q3': self.data['power_consumption'].quantile(0.75),
            'iqr': self.data['power_consumption'].quantile(0.75) - self.data['power_consumption'].quantile(0.25),
            'skewness': self.data['power_consumption'].skew(),
            'kurtosis': self.data['power_consumption'].kurtosis()
        }
        return pd.Series(stats_dict)
    
    def detect_anomalies(self, method='iqr', threshold=3):
        if self.data is None:
            print("No data available. Please load or generate data first.")
            return None
            
        anomalies = pd.Series(False, index=self.data.index)
        
        if method == 'iqr':
            Q1 = self.data['power_consumption'].quantile(0.25)
            Q3 = self.data['power_consumption'].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            anomalies = (self.data['power_consumption'] < lower_bound) | \
                       (self.data['power_consumption'] > upper_bound)
            
        elif method == 'zscore':
            z_scores = np.abs(stats.zscore(self.data['power_consumption']))
            anomalies = z_scores > threshold
            
        self.data['anomaly'] = anomalies
        return anomalies
    
    def temporal_patterns(self):
        if self.data is None:
            print("No data available. Please load or generate data first.")
            return None
            
        patterns = {}
        
        patterns['hourly'] = self.data.groupby(self.data.index.hour)['power_consumption'].agg(['mean', 'std', 'count'])
        
        patterns['daily'] = self.data.groupby(self.data.index.dayofweek)['power_consumption'].agg(['mean', 'std', 'count'])
        patterns['daily'].index = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        
        patterns['monthly'] = self.data.groupby(self.data.index.month)['power_consumption'].agg(['mean', 'std', 'count'])
        
        pivot_table = self.data.pivot_table(
            values='power_consumption',
            index=self.data.index.hour,
            columns=self.data.index.dayofweek,
            aggfunc='mean'
        )
        pivot_table.columns = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        patterns['heatmap_data'] = pivot_table
        
        return patterns
    
    def peak_detection(self, threshold_percentile=95):
        if self.data is None:
            print("No data available. Please load or generate data first.")
            return None
            
        threshold = np.percentile(self.data['power_consumption'], threshold_percentile)
        peaks = self.data['power_consumption'] > threshold
        
        peak_periods = []
        current_period = []
        
        for i, is_peak in enumerate(peaks):
            if is_peak:
                current_period.append(self.data.index[i])
            elif current_period:
                peak_periods.append({
                    'start': current_period[0],
                    'end': current_period[-1],
                    'duration': len(current_period),
                    'max_value': self.data.loc[current_period, 'power_consumption'].max()
                })
                current_period = []
        
        if current_period:
            peak_periods.append({
                'start': current_period[0],
                'end': current_period[-1],
                'duration': len(current_period),
                'max_value': self.data.loc[current_period, 'power_consumption'].max()
            })
        
        return pd.DataFrame(peak_periods) if peak_periods else pd.DataFrame()
    
    def forecast_consumption(self, periods=24, test_size=0.2):
        if self.data is None:
            print("No data available. Please load or generate data first.")
            return None
            
        self.data['hour'] = self.data.index.hour
        self.data['day_of_week'] = self.data.index.dayofweek
        self.data['day_of_year'] = self.data.index.dayofyear
        self.data['month'] = self.data.index.month
        
        features = ['hour', 'day_of_week', 'day_of_year', 'month']
        X = self.data[features].values
        y = self.data['power_consumption'].values
        
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        
        last_date = self.data.index[-1]
        future_dates = pd.date_range(start=last_date + timedelta(hours=1), periods=periods, freq='H')
        future_features = pd.DataFrame({
            'hour': future_dates.hour,
            'day_of_week': future_dates.dayofweek,
            'day_of_year': future_dates.dayofyear,
            'month': future_dates.month
        })
        future_forecast = model.predict(future_features)
        
        return {
            'model': model,
            'test_predictions': predictions,
            'test_actual': y_test,
            'forecast': pd.Series(future_forecast, index=future_dates),
            'r2_score': model.score(X_test, y_test),
            'feature_importance': pd.Series(model.coef_, index=features)
        }
    
    def energy_cost_analysis(self, cost_per_kwh=0.12):
        if self.data is None:
            print("No data available. Please load or generate data first.")
            return None
            
        power_kw = self.data['power_consumption'] / 1000
        hours = 1
        energy_kwh = power_kw * hours
        
        daily_cost = energy_kwh.resample('D').sum() * cost_per_kwh
        monthly_cost = energy_kwh.resample('ME').sum() * cost_per_kwh
        total_cost = energy_kwh.sum() * cost_per_kwh
        
        peak_hours = self.data[self.data.index.hour.isin([16, 17, 18, 19, 20])]
        off_peak_hours = self.data[~self.data.index.hour.isin([16, 17, 18, 19, 20])]
        
        potential_savings = {
            'shift_10_percent_peak_to_offpeak': (peak_hours['power_consumption'].sum() * 0.1 * cost_per_kwh / 1000),
            'reduce_weekend_consumption_by_20_percent': (self.data[self.data.index.dayofweek.isin([5, 6])]['power_consumption'].sum() * 0.2 * cost_per_kwh / 1000)
        }
        
        return {
            'total_energy_kwh': energy_kwh.sum(),
            'total_cost_usd': total_cost,
            'daily_cost': daily_cost,
            'monthly_cost': monthly_cost,
            'avg_daily_cost': daily_cost.mean(),
            'peak_hours_avg_consumption': peak_hours['power_consumption'].mean(),
            'off_peak_avg_consumption': off_peak_hours['power_consumption'].mean(),
            'potential_savings': potential_savings
        }
    
    def plot_analysis(self):
        if self.data is None:
            print("No data available. Please load or generate data first.")
            return
            
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        
        axes[0, 0].plot(self.data.index, self.data['power_consumption'], 
                       linewidth=1, color='blue', alpha=0.7)
        if 'anomaly' in self.data.columns:
            anomalies = self.data[self.data['anomaly']]
            axes[0, 0].scatter(anomalies.index, anomalies['power_consumption'], 
                              color='red', s=50, label='Anomalies')
        axes[0, 0].set_title('Power Consumption Over Time', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Power (Watts)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].hist(self.data['power_consumption'], bins=50, color='skyblue', 
                       edgecolor='black', alpha=0.7)
        axes[0, 1].axvline(self.data['power_consumption'].mean(), color='red', 
                          linestyle='dashed', linewidth=2, label=f'Mean: {self.data["power_consumption"].mean():.1f}')
        axes[0, 1].axvline(self.data['power_consumption'].median(), color='green', 
                          linestyle='dashed', linewidth=2, label=f'Median: {self.data["power_consumption"].median():.1f}')
        axes[0, 1].set_title('Power Consumption Distribution', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Power (Watts)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        hourly_pattern = self.data.groupby(self.data.index.hour)['power_consumption'].mean()
        axes[1, 0].bar(hourly_pattern.index, hourly_pattern.values, color='coral', alpha=0.7)
        axes[1, 0].set_title('Average Hourly Consumption Pattern', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Hour of Day')
        axes[1, 0].set_ylabel('Average Power (Watts)')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        daily_pattern = self.data.groupby(self.data.index.dayofweek)['power_consumption'].mean()
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        axes[1, 1].bar(days, daily_pattern.values, color='lightgreen', alpha=0.7)
        axes[1, 1].set_title('Average Daily Consumption Pattern', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Day of Week')
        axes[1, 1].set_ylabel('Average Power (Watts)')
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        self.data['hour'] = self.data.index.hour
        self.data.boxplot(column='power_consumption', by='hour', ax=axes[2, 0])
        axes[2, 0].set_title('Power Consumption Distribution by Hour', fontsize=12, fontweight='bold')
        axes[2, 0].set_xlabel('Hour of Day')
        axes[2, 0].set_ylabel('Power (Watts)')
        axes[2, 0].grid(True, alpha=0.3)
        
        pivot_data = self.data.pivot_table(
            values='power_consumption',
            index=self.data.index.hour,
            columns=self.data.index.dayofweek,
            aggfunc='mean'
        )
        im = axes[2, 1].imshow(pivot_data.values, aspect='auto', cmap='YlOrRd')
        axes[2, 1].set_xticks(range(7))
        axes[2, 1].set_xticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
        axes[2, 1].set_yticks(range(0, 24, 3))
        axes[2, 1].set_yticklabels(range(0, 24, 3))
        axes[2, 1].set_title('Consumption Heatmap (Hour vs Day)', fontsize=12, fontweight='bold')
        axes[2, 1].set_xlabel('Day of Week')
        axes[2, 1].set_ylabel('Hour of Day')
        plt.colorbar(im, ax=axes[2, 1], label='Power (Watts)')
        
        plt.suptitle('Power Consumption Analysis Dashboard', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.show()
    
    def generate_report(self):
        if self.data is None:
            print("No data available. Please load or generate data first.")
            return
            
        print("=" * 60)
        print("POWER CONSUMPTION ANALYSIS REPORT")
        print("=" * 60)
        
        print("\n1. BASIC STATISTICS")
        print("-" * 40)
        stats = self.basic_statistics()
        if stats is not None:
            for key, value in stats.items():
                print(f"{key.capitalize():12s}: {value:8.2f}")
        
        print("\n2. TEMPORAL PATTERNS")
        print("-" * 40)
        patterns = self.temporal_patterns()
        
        if patterns is not None:
            print("\nPeak Hour (highest avg consumption):")
            peak_hour = patterns['hourly']['mean'].idxmax()
            print(f"  Hour {peak_hour}: {patterns['hourly'].loc[peak_hour, 'mean']:.1f} Watts")
            
            print("\nLowest Hour (lowest avg consumption):")
            low_hour = patterns['hourly']['mean'].idxmin()
            print(f"  Hour {low_hour}: {patterns['hourly'].loc[low_hour, 'mean']:.1f} Watts")
            
            print("\nHighest Consumption Day:")
            peak_day = patterns['daily']['mean'].idxmax()
            print(f"  {peak_day}: {patterns['daily'].loc[peak_day, 'mean']:.1f} Watts")
        
        anomalies = self.detect_anomalies()
        if anomalies is not None:
            print(f"\n3. ANOMALIES DETECTED: {anomalies.sum()}")
            if anomalies.sum() > 0:
                print(f"   Percentage of anomalies: {anomalies.sum()/len(anomalies)*100:.2f}%")
        
        print("\n4. ENERGY COST ANALYSIS")
        print("-" * 40)
        cost_analysis = self.energy_cost_analysis()
        if cost_analysis is not None:
            print(f"Total Energy Consumed: {cost_analysis['total_energy_kwh']:.2f} kWh")
            print(f"Total Cost: ${cost_analysis['total_cost_usd']:.2f}")
            print(f"Average Daily Cost: ${cost_analysis['avg_daily_cost']:.2f}")
            
            print("\nPotential Savings Opportunities:")
            for saving, amount in cost_analysis['potential_savings'].items():
                print(f"  - {saving.replace('_', ' ').title()}: ${amount:.2f}")
        
        print("\n" + "=" * 60)


if __name__ == "__main__":
    print("Power Consumption Data Analyzer")
    print("=" * 40)
    
    analyzer = PowerConsumptionAnalyzer()
    
    print("\nGenerating sample data...")
    analyzer.generate_sample_data(days=60, freq='1h')
    print(f"Generated {len(analyzer.data)} hours of data")
    
    print("\nRunning analysis...")
    analyzer.generate_report()
    
    print("\nGenerating visualizations...")
    analyzer.plot_analysis()
    
    print("\nGenerating forecast...")
    forecast_results = analyzer.forecast_consumption(periods=48)
    if forecast_results is not None:
        print(f"\nForecast R Score: {forecast_results['r2_score']:.3f}")
        print(f"Next 48-hour forecast (first 10 values):")
        print(forecast_results['forecast'].head(10))
    
    patterns = analyzer.temporal_patterns()
    if patterns is not None:
        print("\nHourly consumption pattern (first 5 hours):")
        print(patterns['hourly'].head())
    
    peaks = analyzer.peak_detection(threshold_percentile=90)
    if peaks is not None and len(peaks) > 0:
        print(f"\nNumber of peak periods detected: {len(peaks)}")
        print("Longest peak period:")
        longest_peak = peaks.loc[peaks['duration'].idxmax()]
        print(f"  Duration: {longest_peak['duration']} hours")
        print(f"  Max value: {longest_peak['max_value']:.1f} Watts")
    
    print("\n" + "=" * 40)
    print("Analysis completed successfully!")