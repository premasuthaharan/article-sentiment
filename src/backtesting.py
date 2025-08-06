"""
Backtesting Framework for Trading Signal Performance Analysis

This module provides comprehensive backtesting capabilities to evaluate
the performance of sentiment-based trading signals against historical data.

Features:
- Historical signal simulation
- Performance metrics calculation
- Risk-adjusted returns analysis
- Portfolio-level backtesting
- Benchmark comparison
- Detailed reporting

Author: Market Sentiment Analyzer Team
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
import warnings
import yfinance as yf

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TradeType(Enum):
    """Enumeration for trade types"""
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass
class Trade:
    """Individual trade record"""
    symbol: str
    trade_type: TradeType
    entry_date: datetime
    entry_price: float
    exit_date: Optional[datetime] = None
    exit_price: Optional[float] = None
    quantity: int = 100
    signal_confidence: float = 0.0
    signal_strength: float = 0.0
    
    @property
    def is_open(self) -> bool:
        """Check if trade is still open"""
        return self.exit_date is None
    
    @property
    def holding_period(self) -> int:
        """Get holding period in days"""
        if self.exit_date:
            return (self.exit_date - self.entry_date).days
        return 0
    
    @property
    def return_pct(self) -> float:
        """Calculate return percentage"""
        if not self.exit_price:
            return 0.0
        
        if self.trade_type == TradeType.BUY:
            return ((self.exit_price - self.entry_price) / self.entry_price) * 100
        else:  # SELL (short)
            return ((self.entry_price - self.exit_price) / self.entry_price) * 100
    
    @property
    def profit_loss(self) -> float:
        """Calculate absolute profit/loss"""
        if not self.exit_price:
            return 0.0
        
        return (self.return_pct / 100) * (self.entry_price * self.quantity)


@dataclass
class BacktestResult:
    """Comprehensive backtest results"""
    
    # Basic metrics
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    
    # Returns
    total_return: float = 0.0
    annualized_return: float = 0.0
    avg_trade_return: float = 0.0
    best_trade: float = 0.0
    worst_trade: float = 0.0
    
    # Risk metrics
    max_drawdown: float = 0.0
    volatility: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    
    # Portfolio metrics
    initial_capital: float = 100000.0
    final_capital: float = 0.0
    max_capital: float = 0.0
    
    # Time metrics
    start_date: datetime = None
    end_date: datetime = None
    backtest_period_days: int = 0
    avg_holding_period: float = 0.0
    
    # Trades
    trades: List[Trade] = field(default_factory=list)
    
    # Performance series
    portfolio_values: pd.Series = field(default_factory=pd.Series)
    benchmark_values: pd.Series = field(default_factory=pd.Series)
    
    def to_dict(self) -> Dict:
        """Convert results to dictionary"""
        return {
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades,
            'losing_trades': self.losing_trades,
            'win_rate': self.win_rate,
            'total_return': self.total_return,
            'annualized_return': self.annualized_return,
            'avg_trade_return': self.avg_trade_return,
            'best_trade': self.best_trade,
            'worst_trade': self.worst_trade,
            'max_drawdown': self.max_drawdown,
            'volatility': self.volatility,
            'sharpe_ratio': self.sharpe_ratio,
            'sortino_ratio': self.sortino_ratio,
            'initial_capital': self.initial_capital,
            'final_capital': self.final_capital,
            'max_capital': self.max_capital,
            'backtest_period_days': self.backtest_period_days,
            'avg_holding_period': self.avg_holding_period
        }


class BacktestEngine:
    """
    Comprehensive backtesting engine for sentiment-based trading strategies.
    
    Features:
    - Historical data integration with yfinance
    - Signal-based trade execution simulation
    - Portfolio performance tracking
    - Risk metrics calculation
    - Benchmark comparison
    """
    
    def __init__(self, 
                 initial_capital: float = 100000.0,
                 commission_per_trade: float = 5.0,
                 risk_free_rate: float = 0.02):
        """
        Initialize backtesting engine.
        
        Args:
            initial_capital: Starting portfolio value
            commission_per_trade: Trading commission per trade
            risk_free_rate: Risk-free rate for Sharpe ratio calculation
        """
        self.initial_capital = initial_capital
        self.commission_per_trade = commission_per_trade
        self.risk_free_rate = risk_free_rate
        
        # Internal state
        self.trades: List[Trade] = []
        self.portfolio_history: List[Dict] = []
        self.current_positions: Dict[str, Trade] = {}
        
        logger.info(f"🏦 Backtest engine initialized with ${initial_capital:,.2f} capital")
    
    def run_backtest(self, 
                    signals_df: pd.DataFrame,
                    start_date: str = None,
                    end_date: str = None,
                    benchmark_symbol: str = "SPY",
                    holding_period_days: int = 5) -> BacktestResult:
        """
        Run complete backtesting simulation.
        
        Args:
            signals_df: DataFrame with columns ['symbol', 'signal_type', 'date', 'confidence', 'strength']
            start_date: Start date for backtest (YYYY-MM-DD)
            end_date: End date for backtest (YYYY-MM-DD)
            benchmark_symbol: Symbol for benchmark comparison
            holding_period_days: Default holding period for trades
            
        Returns:
            BacktestResult with comprehensive performance metrics
        """
        logger.info("🚀 Starting backtesting simulation...")
        
        # Validate and prepare data
        signals_df = self._prepare_signals_data(signals_df, start_date, end_date)
        
        if signals_df.empty:
            logger.warning("No signals found in the specified date range")
            return BacktestResult()
        
        # Reset state
        self._reset_state()
        
        # Get date range
        start_dt = pd.to_datetime(signals_df['date'].min())
        end_dt = pd.to_datetime(signals_df['date'].max())
        
        logger.info(f"📅 Backtest period: {start_dt.date()} to {end_dt.date()}")
        logger.info(f"📊 Processing {len(signals_df)} signals...")
        
        # Download benchmark data
        benchmark_data = self._get_price_data(benchmark_symbol, start_dt, end_dt)
        
        # Process signals chronologically
        current_capital = self.initial_capital
        
        for idx, signal_row in signals_df.iterrows():
            # Execute trade based on signal
            trade_result = self._execute_signal(
                signal_row, 
                current_capital, 
                holding_period_days
            )
            
            if trade_result:
                current_capital = trade_result
        
        # Close any remaining open positions
        self._close_all_positions(end_dt)
        
        # Calculate final results
        result = self._calculate_performance_metrics(
            start_dt, end_dt, benchmark_data, benchmark_symbol
        )
        
        logger.info(f"✅ Backtest completed: {result.total_trades} trades executed")
        logger.info(f"📈 Total return: {result.total_return:.2f}%")
        logger.info(f"🎯 Win rate: {result.win_rate:.1f}%")
        
        return result
    
    def _prepare_signals_data(self, 
                             signals_df: pd.DataFrame, 
                             start_date: str = None, 
                             end_date: str = None) -> pd.DataFrame:
        """Prepare and validate signals data"""
        
        # Required columns
        required_cols = ['symbol', 'signal_type', 'date']
        for col in required_cols:
            if col not in signals_df.columns:
                raise ValueError(f"Required column '{col}' not found in signals data")
        
        # Convert date column
        signals_df = signals_df.copy()
        signals_df['date'] = pd.to_datetime(signals_df['date'])
        
        # Add default values for optional columns
        if 'confidence' not in signals_df.columns:
            signals_df['confidence'] = 0.5
        if 'strength' not in signals_df.columns:
            signals_df['strength'] = 0.5
        
        # Filter by date range
        if start_date:
            signals_df = signals_df[signals_df['date'] >= pd.to_datetime(start_date)]
        if end_date:
            signals_df = signals_df[signals_df['date'] <= pd.to_datetime(end_date)]
        
        # Sort by date
        signals_df = signals_df.sort_values('date').reset_index(drop=True)
        
        # Filter for actionable signals (exclude HOLD)
        actionable_signals = signals_df[
            signals_df['signal_type'].isin(['BUY', 'SELL', 'STRONG_BUY', 'STRONG_SELL'])
        ].copy()
        
        return actionable_signals
    
    def _execute_signal(self, 
                       signal_row: pd.Series, 
                       current_capital: float,
                       holding_period_days: int) -> Optional[float]:
        """Execute a trading signal"""
        
        symbol = signal_row['symbol']
        signal_type = signal_row['signal_type']
        signal_date = signal_row['date']
        confidence = signal_row.get('confidence', 0.5)
        strength = signal_row.get('strength', 0.5)
        
        # Skip market-wide signals for individual stock backtesting
        if symbol in ['MARKET', 'GENERAL']:
            logger.debug(f"Skipping market-wide signal for {symbol}")
            return current_capital
        
        logger.debug(f"Processing signal: {signal_type} for {symbol} on {signal_date.date()}")
        
        # Get price data for the symbol
        try:
            price_data = self._get_price_data(symbol, signal_date, signal_date + timedelta(days=30))
            if price_data.empty:
                logger.warning(f"No price data available for {symbol} on {signal_date.date()}")
                return current_capital
            
            # Get entry price (next trading day after signal)
            entry_date = self._get_next_trading_day(price_data, signal_date)
            if entry_date is None:
                logger.warning(f"No trading day found after {signal_date.date()} for {symbol}")
                return current_capital
            
            entry_price = price_data.loc[entry_date, 'Close']
            logger.debug(f"Entry price for {symbol}: ${entry_price:.2f} on {entry_date.date()}")
            
        except Exception as e:
            logger.warning(f"Failed to get price data for {symbol}: {e}")
            return current_capital
        
        # Calculate position size based on confidence and available capital
        position_size = self._calculate_position_size(
            current_capital, entry_price, confidence, strength
        )
        
        if position_size <= 0:
            logger.warning(f"Position size too small for {symbol}: {position_size} shares (capital: ${current_capital:.2f}, price: ${entry_price:.2f})")
            return current_capital
        
        logger.info(f"📊 Calculated position size for {symbol}: {position_size} shares (${position_size * entry_price:.2f})")
        
        # Create trade
        trade_type = TradeType.BUY if signal_type in ['BUY', 'STRONG_BUY'] else TradeType.SELL
        
        trade = Trade(
            symbol=symbol,
            trade_type=trade_type,
            entry_date=entry_date,
            entry_price=entry_price,
            quantity=position_size,
            signal_confidence=confidence,
            signal_strength=strength
        )
        
        # Close existing position if any
        if symbol in self.current_positions:
            current_capital = self._close_position(
                self.current_positions[symbol], entry_date, entry_price, current_capital
            )
        
        # Open new position
        self.current_positions[symbol] = trade
        
        # Calculate exit date and price
        exit_date = entry_date + timedelta(days=holding_period_days)
        exit_price = self._get_exit_price(price_data, exit_date)
        
        if exit_price:
            current_capital = self._close_position(trade, exit_date, exit_price, current_capital)
        
        return current_capital
    
    def _calculate_position_size(self, 
                                capital: float, 
                                price: float, 
                                confidence: float, 
                                strength: float) -> int:
        """Calculate position size based on available capital and signal quality"""
        
        # Base allocation (e.g., 5% of capital per trade)
        base_allocation = 0.05
        
        # Adjust based on confidence and strength
        confidence_multiplier = 0.5 + (confidence * 1.5)  # 0.5x to 2x
        strength_multiplier = 0.5 + (strength * 1.5)      # 0.5x to 2x
        
        # Final allocation percentage
        allocation_pct = base_allocation * confidence_multiplier * strength_multiplier
        allocation_pct = min(allocation_pct, 0.20)  # Cap at 20% per trade
        
        # Calculate number of shares
        allocation_amount = capital * allocation_pct
        shares = int(allocation_amount / price)
        
        return max(shares, 0)
    
    def _get_price_data(self, symbol: str, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """Get historical price data for symbol"""
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(
                start=start_date.strftime('%Y-%m-%d'),
                end=end_date.strftime('%Y-%m-%d'),
                actions=False
            )
            
            # Convert timezone-aware index to timezone-naive for comparison
            if data.index.tz is not None:
                data.index = data.index.tz_localize(None)
            
            return data
        except Exception as e:
            logger.debug(f"Failed to download data for {symbol}: {e}")
            return pd.DataFrame()
    
    def _get_next_trading_day(self, price_data: pd.DataFrame, signal_date: datetime) -> Optional[datetime]:
        """Get next available trading day after signal date"""
        try:
            available_dates = price_data.index
            
            # Ensure signal_date is timezone-naive for comparison
            if hasattr(signal_date, 'tz_localize'):
                signal_date = signal_date.tz_localize(None)
            elif hasattr(signal_date, 'tz'):
                signal_date = signal_date.replace(tzinfo=None)
            
            future_dates = available_dates[available_dates > signal_date]
            
            if len(future_dates) > 0:
                return future_dates[0]
        except Exception as e:
            logger.debug(f"Error finding next trading day: {e}")
        
        return None
    
    def _get_exit_price(self, price_data: pd.DataFrame, exit_date: datetime) -> Optional[float]:
        """Get exit price for given exit date"""
        try:
            # Ensure exit_date is timezone-naive for comparison
            if hasattr(exit_date, 'tz_localize'):
                exit_date = exit_date.tz_localize(None)
            elif hasattr(exit_date, 'tz'):
                exit_date = exit_date.replace(tzinfo=None)
            
            # Find closest trading day
            available_dates = price_data.index
            future_dates = available_dates[available_dates >= exit_date]
            
            if len(future_dates) > 0:
                closest_date = future_dates[0]
                return price_data.loc[closest_date, 'Close']
        except (IndexError, KeyError, Exception) as e:
            logger.debug(f"Error getting exit price: {e}")
        
        # Use last available price as fallback
        if not price_data.empty:
            return price_data['Close'].iloc[-1]
        return None
    
    def _close_position(self, 
                       trade: Trade, 
                       exit_date: datetime, 
                       exit_price: float, 
                       current_capital: float) -> float:
        """Close a trading position and update capital"""
        
        trade.exit_date = exit_date
        trade.exit_price = exit_price
        
        # Calculate profit/loss
        profit_loss = trade.profit_loss
        
        # Subtract commission
        profit_loss -= self.commission_per_trade
        
        # Update capital
        new_capital = current_capital + profit_loss
        
        # Add to trades history
        self.trades.append(trade)
        
        # Remove from current positions
        if trade.symbol in self.current_positions:
            del self.current_positions[trade.symbol]
        
        # Log trade
        logger.debug(f"Closed {trade.trade_type.value} {trade.symbol}: "
                    f"{trade.return_pct:.2f}% return, P&L: ${profit_loss:.2f}")
        
        return new_capital
    
    def _close_all_positions(self, final_date: datetime):
        """Close all remaining open positions"""
        for symbol, trade in list(self.current_positions.items()):
            # Get final price
            try:
                price_data = self._get_price_data(symbol, final_date - timedelta(days=5), final_date)
                if not price_data.empty:
                    final_price = price_data['Close'].iloc[-1]
                    self._close_position(trade, final_date, final_price, self.initial_capital)
            except Exception as e:
                logger.debug(f"Failed to close position for {symbol}: {e}")
    
    def _calculate_performance_metrics(self, 
                                     start_date: datetime, 
                                     end_date: datetime,
                                     benchmark_data: pd.DataFrame,
                                     benchmark_symbol: str) -> BacktestResult:
        """Calculate comprehensive performance metrics"""
        
        if not self.trades:
            return BacktestResult(
                initial_capital=self.initial_capital,
                final_capital=self.initial_capital,
                start_date=start_date,
                end_date=end_date,
                backtest_period_days=(end_date - start_date).days
            )
        
        # Basic trade statistics
        returns = [trade.return_pct for trade in self.trades if trade.exit_price]
        winning_trades = [r for r in returns if r > 0]
        losing_trades = [r for r in returns if r < 0]
        
        total_trades = len(returns)
        win_rate = (len(winning_trades) / total_trades * 100) if total_trades > 0 else 0
        
        # Return metrics
        total_return = sum(returns)
        avg_trade_return = np.mean(returns) if returns else 0
        best_trade = max(returns) if returns else 0
        worst_trade = min(returns) if returns else 0
        
        # Calculate final capital
        final_capital = self.initial_capital
        for trade in self.trades:
            final_capital += trade.profit_loss - self.commission_per_trade
        
        # Time-based metrics
        period_days = (end_date - start_date).days
        years = period_days / 365.25
        annualized_return = ((final_capital / self.initial_capital) ** (1/years) - 1) * 100 if years > 0 else 0
        
        # Risk metrics
        returns_series = pd.Series(returns) if returns else pd.Series([0])
        volatility = returns_series.std() * np.sqrt(252) if len(returns) > 1 else 0  # Annualized
        
        # Sharpe ratio
        excess_returns = returns_series - (self.risk_free_rate / 252)  # Daily risk-free rate
        sharpe_ratio = excess_returns.mean() / excess_returns.std() * np.sqrt(252) if excess_returns.std() > 0 else 0
        
        # Sortino ratio (only downside volatility)
        downside_returns = returns_series[returns_series < 0]
        downside_std = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 1 else volatility
        sortino_ratio = (annualized_return - self.risk_free_rate * 100) / downside_std if downside_std > 0 else 0
        
        # Maximum drawdown
        cumulative_returns = (1 + returns_series / 100).cumprod()
        rolling_max = cumulative_returns.expanding().max()
        drawdowns = (cumulative_returns - rolling_max) / rolling_max * 100
        max_drawdown = drawdowns.min() if not drawdowns.empty else 0
        
        # Portfolio value series (simplified)
        portfolio_values = pd.Series(
            [self.initial_capital * (1 + total_return/100)],
            index=[end_date]
        )
        
        # Benchmark comparison
        benchmark_values = pd.Series([0], index=[end_date])
        if not benchmark_data.empty:
            benchmark_return = ((benchmark_data['Close'].iloc[-1] / benchmark_data['Close'].iloc[0]) - 1) * 100
            benchmark_values = pd.Series([benchmark_return], index=[end_date])
        
        # Average holding period
        holding_periods = [trade.holding_period for trade in self.trades if trade.exit_date]
        avg_holding_period = np.mean(holding_periods) if holding_periods else 0
        
        return BacktestResult(
            total_trades=total_trades,
            winning_trades=len(winning_trades),
            losing_trades=len(losing_trades),
            win_rate=win_rate,
            total_return=total_return,
            annualized_return=annualized_return,
            avg_trade_return=avg_trade_return,
            best_trade=best_trade,
            worst_trade=worst_trade,
            max_drawdown=max_drawdown,
            volatility=volatility,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            initial_capital=self.initial_capital,
            final_capital=final_capital,
            max_capital=max(final_capital, self.initial_capital),
            start_date=start_date,
            end_date=end_date,
            backtest_period_days=period_days,
            avg_holding_period=avg_holding_period,
            trades=self.trades,
            portfolio_values=portfolio_values,
            benchmark_values=benchmark_values
        )
    
    def _reset_state(self):
        """Reset internal state for new backtest"""
        self.trades = []
        self.portfolio_history = []
        self.current_positions = {}


def create_sample_signals(symbols: List[str], 
                         start_date: str = "2023-01-01", 
                         end_date: str = "2023-12-31") -> pd.DataFrame:
    """Create sample trading signals for backtesting"""
    
    import random
    random.seed(42)  # For reproducible results
    
    signals = []
    current_date = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    
    while current_date <= end_dt:
        # Generate 1-3 signals per week
        if random.random() < 0.3:  # 30% chance per day
            symbol = random.choice(symbols)
            signal_type = random.choice(['BUY', 'SELL', 'STRONG_BUY', 'STRONG_SELL'])
            confidence = random.uniform(0.5, 0.95)
            strength = random.uniform(0.4, 0.9)
            
            signals.append({
                'symbol': symbol,
                'signal_type': signal_type,
                'date': current_date,
                'confidence': confidence,
                'strength': strength
            })
        
        current_date += timedelta(days=1)
    
    return pd.DataFrame(signals)


if __name__ == "__main__":
    # Example usage
    
    # Create sample signals
    symbols = ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'NVDA']
    signals_df = create_sample_signals(symbols, "2023-01-01", "2023-06-30")
    
    print(f"📊 Created {len(signals_df)} sample signals for backtesting")
    
    # Initialize backtesting engine
    engine = BacktestEngine(initial_capital=100000)
    
    # Run backtest
    results = engine.run_backtest(
        signals_df=signals_df,
        holding_period_days=7,
        benchmark_symbol="SPY"
    )
    
    # Display results
    print(f"\n📈 BACKTEST RESULTS:")
    print(f"Total Trades: {results.total_trades}")
    print(f"Win Rate: {results.win_rate:.1f}%")
    print(f"Total Return: {results.total_return:.2f}%")
    print(f"Annualized Return: {results.annualized_return:.2f}%")
    print(f"Sharpe Ratio: {results.sharpe_ratio:.2f}")
    print(f"Max Drawdown: {results.max_drawdown:.2f}%")
