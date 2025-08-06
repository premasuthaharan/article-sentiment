"""
Backtesting Configuration and Optimization Tools

This module provides configuration management and optimization tools
for the backtesting framework to improve signal generation and
performance measurement.

Features:
- Signal threshold optimization
- Performance parameter tuning
- Risk management configuration
- Technical indicator integration

Author: Market Sentiment Analyzer Team
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import itertools
from datetime import datetime, timedelta


@dataclass
class BacktestConfig:
    """Configuration for backtesting optimization"""
    # Signal generation parameters
    confidence_threshold: float = 0.6
    signal_strength_threshold: float = 0.5
    news_volume_threshold: int = 3
    sentiment_consistency_threshold: float = 0.7
    
    # Trading parameters
    initial_capital: float = 100000
    max_position_size: float = 0.1  # Max 10% per position
    transaction_costs: float = 0.001  # 0.1% per trade
    holding_period_days: int = 7
    
    # Risk management
    max_drawdown_limit: float = 0.2  # 20% max drawdown
    stop_loss_pct: float = 0.05  # 5% stop loss
    take_profit_pct: float = 0.15  # 15% take profit
    
    # Technical indicators
    use_technical_indicators: bool = True
    rsi_oversold: int = 30
    rsi_overbought: int = 70
    sma_short_period: int = 20
    sma_long_period: int = 50


class BacktestOptimizer:
    """
    Optimize backtesting parameters using grid search
    and walk-forward analysis
    """
    
    def __init__(self, base_config: BacktestConfig = None):
        """Initialize optimizer with base configuration"""
        self.base_config = base_config or BacktestConfig()
        self.optimization_results = {}
    
    def optimize_signal_thresholds(self, 
                                 signals_df: pd.DataFrame,
                                 price_data: Dict[str, pd.DataFrame],
                                 start_date: str,
                                 end_date: str) -> Dict:
        """
        Optimize signal generation thresholds using grid search
        
        Args:
            signals_df: Historical signals data
            price_data: Dictionary of symbol -> price data
            start_date: Optimization start date
            end_date: Optimization end date
            
        Returns:
            Dictionary with optimal parameters and performance metrics
        """
        
        # Define parameter ranges for optimization
        param_ranges = {
            'confidence_threshold': np.arange(0.5, 0.9, 0.1),
            'signal_strength_threshold': np.arange(0.3, 0.8, 0.1),
            'news_volume_threshold': range(2, 8),
            'sentiment_consistency_threshold': np.arange(0.6, 0.9, 0.1)
        }
        
        best_sharpe = -np.inf
        best_params = {}
        results = []
        
        # Grid search over parameter combinations
        param_combinations = list(itertools.product(*param_ranges.values()))
        
        print(f"Running optimization over {len(param_combinations)} parameter combinations...")
        
        for i, params in enumerate(param_combinations):
            if i % 50 == 0:
                print(f"Progress: {i}/{len(param_combinations)} ({i/len(param_combinations)*100:.1f}%)")
            
            # Create config with current parameters
            config = self._create_config_from_params(params, param_ranges.keys())
            
            # Filter signals based on thresholds
            filtered_signals = self._filter_signals(signals_df, config)
            
            if filtered_signals.empty:
                continue
            
            # Calculate performance metrics
            try:
                metrics = self._calculate_performance_metrics(
                    filtered_signals, price_data, start_date, end_date, config
                )
                
                results.append({
                    'params': dict(zip(param_ranges.keys(), params)),
                    'metrics': metrics
                })
                
                # Track best Sharpe ratio
                if metrics['sharpe_ratio'] > best_sharpe:
                    best_sharpe = metrics['sharpe_ratio']
                    best_params = dict(zip(param_ranges.keys(), params))
                    
            except Exception as e:
                continue
        
        self.optimization_results = {
            'best_params': best_params,
            'best_sharpe': best_sharpe,
            'all_results': results
        }
        
        return self.optimization_results
    
    def _create_config_from_params(self, params: Tuple, param_names: List[str]) -> BacktestConfig:
        """Create BacktestConfig from parameter tuple"""
        config = BacktestConfig()
        
        for name, value in zip(param_names, params):
            setattr(config, name, value)
        
        return config
    
    def _filter_signals(self, signals_df: pd.DataFrame, config: BacktestConfig) -> pd.DataFrame:
        """Filter signals based on configuration thresholds"""
        filtered = signals_df.copy()
        
        # Apply filters if columns exist
        if 'confidence' in filtered.columns:
            filtered = filtered[filtered['confidence'] >= config.confidence_threshold]
        
        if 'signal_strength' in filtered.columns:
            filtered = filtered[filtered['signal_strength'] >= config.signal_strength_threshold]
        
        if 'news_count' in filtered.columns:
            filtered = filtered[filtered['news_count'] >= config.news_volume_threshold]
        
        if 'sentiment_consistency' in filtered.columns:
            filtered = filtered[filtered['sentiment_consistency'] >= config.sentiment_consistency_threshold]
        
        return filtered
    
    def _calculate_performance_metrics(self, 
                                     signals_df: pd.DataFrame,
                                     price_data: Dict[str, pd.DataFrame],
                                     start_date: str,
                                     end_date: str,
                                     config: BacktestConfig) -> Dict:
        """Calculate simplified performance metrics for optimization"""
        
        # Simplified backtest calculation
        returns = []
        
        for _, signal in signals_df.iterrows():
            symbol = signal['symbol']
            signal_date = pd.to_datetime(signal['timestamp'])
            
            if symbol not in price_data:
                continue
            
            prices = price_data[symbol]
            
            # Find entry price
            entry_dates = prices.index[prices.index.date >= signal_date.date()]
            if len(entry_dates) == 0:
                continue
            
            entry_date = entry_dates[0]
            entry_price = prices.loc[entry_date, 'Close']
            
            # Find exit date
            exit_date = entry_date + timedelta(days=config.holding_period_days)
            exit_dates = prices.index[prices.index >= exit_date]
            
            if len(exit_dates) == 0:
                continue
            
            exit_date = exit_dates[0]
            exit_price = prices.loc[exit_date, 'Close']
            
            # Calculate return based on signal type
            if signal['signal_type'] == 'BUY':
                trade_return = (exit_price - entry_price) / entry_price
            elif signal['signal_type'] == 'SELL':
                trade_return = (entry_price - exit_price) / entry_price
            else:  # HOLD
                trade_return = 0
            
            # Apply transaction costs
            trade_return -= config.transaction_costs * 2  # Entry + exit
            
            returns.append(trade_return)
        
        if not returns:
            return {'sharpe_ratio': -np.inf, 'total_return': 0, 'num_trades': 0}
        
        returns = np.array(returns)
        
        # Calculate metrics
        total_return = np.sum(returns)
        avg_return = np.mean(returns)
        std_return = np.std(returns) if len(returns) > 1 else 0
        sharpe_ratio = avg_return / std_return if std_return > 0 else 0
        
        return {
            'sharpe_ratio': sharpe_ratio,
            'total_return': total_return,
            'avg_return': avg_return,
            'volatility': std_return,
            'num_trades': len(returns),
            'win_rate': np.sum(returns > 0) / len(returns)
        }
    
    def walk_forward_analysis(self, 
                            signals_df: pd.DataFrame,
                            start_date: str,
                            end_date: str,
                            window_months: int = 6,
                            step_months: int = 1) -> Dict:
        """
        Perform walk-forward analysis to test parameter stability
        
        Args:
            signals_df: Historical signals data
            start_date: Analysis start date
            end_date: Analysis end date
            window_months: Training window in months
            step_months: Step size in months
            
        Returns:
            Dictionary with walk-forward results
        """
        
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        
        results = []
        current_date = start_dt
        
        while current_date + timedelta(days=window_months*30) <= end_dt:
            train_start = current_date
            train_end = current_date + timedelta(days=window_months*30)
            test_start = train_end
            test_end = min(train_end + timedelta(days=step_months*30), end_dt)
            
            print(f"Training: {train_start.date()} to {train_end.date()}")
            print(f"Testing: {test_start.date()} to {test_end.date()}")
            
            # Split data
            train_signals = signals_df[
                (pd.to_datetime(signals_df['timestamp']) >= train_start) &
                (pd.to_datetime(signals_df['timestamp']) < train_end)
            ]
            
            test_signals = signals_df[
                (pd.to_datetime(signals_df['timestamp']) >= test_start) &
                (pd.to_datetime(signals_df['timestamp']) < test_end)
            ]
            
            if train_signals.empty or test_signals.empty:
                current_date += timedelta(days=step_months*30)
                continue
            
            # Optimize on training data (simplified)
            # In practice, you would run full optimization here
            
            # Test on out-of-sample data
            test_metrics = self._calculate_performance_metrics(
                test_signals, {}, 
                test_start.strftime('%Y-%m-%d'), 
                test_end.strftime('%Y-%m-%d'),
                self.base_config
            )
            
            results.append({
                'train_period': (train_start, train_end),
                'test_period': (test_start, test_end),
                'test_metrics': test_metrics
            })
            
            current_date += timedelta(days=step_months*30)
        
        return {
            'walk_forward_results': results,
            'avg_sharpe': np.mean([r['test_metrics']['sharpe_ratio'] for r in results]),
            'sharpe_stability': np.std([r['test_metrics']['sharpe_ratio'] for r in results])
        }


def create_optimized_config(optimization_results: Dict) -> BacktestConfig:
    """
    Create optimized configuration from optimization results
    
    Args:
        optimization_results: Results from BacktestOptimizer
        
    Returns:
        Optimized BacktestConfig
    """
    
    config = BacktestConfig()
    
    if 'best_params' in optimization_results:
        best_params = optimization_results['best_params']
        
        for param_name, param_value in best_params.items():
            if hasattr(config, param_name):
                setattr(config, param_name, param_value)
    
    return config


def analyze_optimization_results(optimization_results: Dict) -> pd.DataFrame:
    """
    Analyze and visualize optimization results
    
    Args:
        optimization_results: Results from BacktestOptimizer
        
    Returns:
        DataFrame with analysis results
    """
    
    if 'all_results' not in optimization_results:
        return pd.DataFrame()
    
    results = optimization_results['all_results']
    
    # Convert to DataFrame for analysis
    data = []
    for result in results:
        row = result['params'].copy()
        row.update(result['metrics'])
        data.append(row)
    
    df = pd.DataFrame(data)
    
    # Add analysis columns
    df['rank_sharpe'] = df['sharpe_ratio'].rank(ascending=False)
    df['rank_return'] = df['total_return'].rank(ascending=False)
    df['rank_trades'] = df['num_trades'].rank(ascending=False)
    
    # Combined score (weighted average of ranks)
    df['combined_score'] = (
        0.5 * df['rank_sharpe'] +
        0.3 * df['rank_return'] +
        0.2 * df['rank_trades']
    )
    
    return df.sort_values('combined_score')


if __name__ == "__main__":
    # Example usage
    print("Backtesting Optimization Tools")
    print("=" * 40)
    
    # Create sample configuration
    config = BacktestConfig()
    print(f"Default confidence threshold: {config.confidence_threshold}")
    print(f"Default signal strength threshold: {config.signal_strength_threshold}")
    print(f"Default max position size: {config.max_position_size}")
    
    # Initialize optimizer
    optimizer = BacktestOptimizer(config)
    print("\nOptimizer initialized with default configuration")
    
    print("\nUse this module to:")
    print("1. Optimize signal generation parameters")
    print("2. Perform walk-forward analysis")
    print("3. Create optimized configurations")
    print("4. Analyze optimization results")
