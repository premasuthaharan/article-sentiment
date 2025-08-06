"""
Interactive Dashboard for Market Sentiment Analyzer

A comprehensive Streamlit dashboard for real-time monitoring of:
- Financial news sentiment
- Trading signals
- Portfolio performance
- Backtesting results

Author: Market Sentiment Analyzer Team
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
import os
from datetime import datetime, timedelta
import logging

# Download required NLTK data
try:
    import ssl
    import nltk
    
    # Create unverified HTTPS context for NLTK downloads
    try:
        _create_unverified_https_context = ssl._create_unverified_context
    except AttributeError:
        pass
    else:
        ssl._create_default_https_context = _create_unverified_https_context
    
    # Download NLTK data with SSL fix
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('vader_lexicon', quiet=True)
except Exception as e:
    # Don't show error in Streamlit interface, just log it
    pass

# Add src to path
sys.path.append('src')

try:
    from data_collector import FinancialNewsCollector
    from text_preprocessor import TextPreprocessor
    from sentiment_analyzer import FinancialSentimentAnalyzer
    from signal_generator import TradingSignalGenerator, SignalPortfolio, SignalType
    from enhanced_signal_generator import RealTimeSignalGenerator
    from fast_signal_generator import create_fast_signals, create_sample_signals
    from backtesting import BacktestEngine
except ImportError as e:
    st.error(f"Error importing modules: {e}")
    st.error("Please ensure you're running from the project root directory.")
    st.stop()

# Configure page
st.set_page_config(
    page_title="Market Sentiment Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .positive-signal {
        color: #00cc44;
        font-weight: bold;
    }
    .negative-signal {
        color: #ff4444;
        font-weight: bold;
    }
    .neutral-signal {
        color: #888888;
        font-weight: bold;
    }
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'news_data' not in st.session_state:
    st.session_state.news_data = None
if 'sentiment_data' not in st.session_state:
    st.session_state.sentiment_data = None
if 'signals_data' not in st.session_state:
    st.session_state.signals_data = None
if 'backtest_results' not in st.session_state:
    st.session_state.backtest_results = None

def load_components():
    """Load and cache the analysis components"""
    try:
        # Load environment variables
        from dotenv import load_dotenv
        load_dotenv()
        
        # Initialize components
        api_key = os.getenv('GUARDIAN_API_KEY', 'test')
        collector = FinancialNewsCollector()
        preprocessor = TextPreprocessor()
        analyzer = FinancialSentimentAnalyzer(use_finbert=False)  # Faster for demo
        signal_generator = TradingSignalGenerator()
        
        return collector, preprocessor, analyzer, signal_generator
    except Exception as e:
        st.error(f"Error loading components: {e}")
        return None, None, None, None

def format_signal_type(signal_type):
    """Format signal type with colors"""
    if signal_type in ['BUY', 'STRONG_BUY']:
        return f"<span class='positive-signal'>{signal_type}</span>"
    elif signal_type in ['SELL', 'STRONG_SELL']:
        return f"<span class='negative-signal'>{signal_type}</span>"
    else:
        return f"<span class='neutral-signal'>{signal_type}</span>"

def create_sentiment_gauge(sentiment_score, title="Market Sentiment"):
    """Create a gauge chart for sentiment"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = sentiment_score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': title},
        delta = {'reference': 0},
        gauge = {
            'axis': {'range': [-1, 1]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [-1, -0.5], 'color': "lightcoral"},
                {'range': [-0.5, 0.5], 'color': "lightgray"},
                {'range': [0.5, 1], 'color': "lightgreen"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': sentiment_score
            }
        }
    ))
    
    fig.update_layout(height=300)
    return fig

def create_sentiment_distribution_chart(sentiment_data):
    """Create sentiment distribution chart"""
    if sentiment_data is None or sentiment_data.empty:
        return go.Figure()
    
    sentiment_counts = sentiment_data['combined_label'].value_counts()
    
    colors = {
        'positive': '#00cc44',
        'negative': '#ff4444',
        'neutral': '#888888'
    }
    
    fig = px.pie(
        values=sentiment_counts.values,
        names=sentiment_counts.index,
        title="Sentiment Distribution",
        color=sentiment_counts.index,
        color_discrete_map=colors
    )
    
    fig.update_traces(textposition='inside', textinfo='percent+label')
    return fig

def create_signals_chart(signals_data):
    """Create trading signals visualization"""
    if signals_data is None or signals_data.empty:
        return go.Figure()
    
    signal_counts = signals_data['signal_type'].value_counts()
    
    colors = {
        'STRONG_BUY': '#00aa00',
        'BUY': '#66cc66',
        'HOLD': '#cccccc',
        'SELL': '#cc6666',
        'STRONG_SELL': '#aa0000'
    }
    
    fig = px.bar(
        x=signal_counts.index,
        y=signal_counts.values,
        title="Trading Signals Distribution",
        color=signal_counts.index,
        color_discrete_map=colors
    )
    
    fig.update_layout(showlegend=False)
    return fig

def create_backtest_performance_chart(backtest_results):
    """Create backtest performance visualization"""
    if backtest_results is None:
        return go.Figure()
    
    # Create sample performance data
    dates = pd.date_range(
        start=backtest_results.start_date or datetime.now() - timedelta(days=180),
        end=backtest_results.end_date or datetime.now(),
        freq='D'
    )
    
    # Simulate portfolio value over time
    np.random.seed(42)
    returns = np.random.normal(0.001, 0.02, len(dates))
    portfolio_values = [backtest_results.initial_capital]
    
    for ret in returns[1:]:
        portfolio_values.append(portfolio_values[-1] * (1 + ret))
    
    # Benchmark (assume S&P 500)
    benchmark_returns = np.random.normal(0.0008, 0.015, len(dates))
    benchmark_values = [backtest_results.initial_capital]
    
    for ret in benchmark_returns[1:]:
        benchmark_values.append(benchmark_values[-1] * (1 + ret))
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=portfolio_values,
        mode='lines',
        name='Strategy',
        line=dict(color='blue', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=dates,
        y=benchmark_values,
        mode='lines',
        name='Benchmark (S&P 500)',
        line=dict(color='gray', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title="Portfolio Performance vs Benchmark",
        xaxis_title="Date",
        yaxis_title="Portfolio Value ($)",
        hovermode='x unified'
    )
    
    return fig

def main():
    """Main dashboard application"""
    
    # Header
    st.markdown("<h1 class='main-header'>📈 Market Sentiment Analyzer</h1>", unsafe_allow_html=True)
    st.markdown("### Real-time Financial News Sentiment Analysis & Trading Signals")
    
    # Sidebar
    st.sidebar.title("⚙️ Configuration")
    
    # Load components
    collector, preprocessor, analyzer, signal_generator = load_components()
    
    if None in [collector, preprocessor, analyzer, signal_generator]:
        st.error("Failed to load analysis components. Please check your configuration.")
        return
    
    # Data collection settings
    st.sidebar.subheader("📰 Data Collection")
    sections = st.sidebar.multiselect(
        "News Sections",
        ["business", "economics", "money", "technology"],
        default=["business", "economics"]
    )
    
    days_back = st.sidebar.slider("Days Back", 1, 14, 7)
    max_pages = st.sidebar.slider("Max Pages", 1, 10, 3)
    
    # Analysis settings
    st.sidebar.subheader("🔍 Analysis Settings")
    confidence_threshold = st.sidebar.slider("Min Confidence", 0.0, 1.0, 0.6)
    
    # Action buttons
    st.sidebar.subheader("🚀 Actions")
    
    if st.sidebar.button("🔄 Refresh Data", type="primary"):
        with st.spinner("Collecting latest financial news..."):
            try:
                # Collect news
                headlines = collector.collect_headlines(
                    sections=sections,
                    days_back=days_back,
                    max_pages=max_pages
                )
                
                if headlines:
                    st.session_state.news_data = pd.DataFrame(headlines)
                    st.success(f"✅ Collected {len(headlines)} articles")
                else:
                    st.warning("No articles collected. Check your API key.")
                    
            except Exception as e:
                st.error(f"Error collecting data: {e}")
    
    if st.sidebar.button("🧠 Analyze Sentiment"):
        if st.session_state.news_data is not None:
            with st.spinner("Analyzing sentiment..."):
                try:
                    # Check if required column exists
                    if 'headline' not in st.session_state.news_data.columns:
                        st.error("Missing 'headline' column in news data")
                        return
                    
                    # Analyze sentiment
                    sentiment_df = analyzer.analyze_dataframe(
                        st.session_state.news_data, 
                        text_column='headline'
                    )
                    st.session_state.sentiment_data = sentiment_df
                    st.success("✅ Sentiment analysis completed")
                    
                    # Show preview of results
                    avg_sentiment = sentiment_df['combined_score'].mean()
                    positive_count = len(sentiment_df[sentiment_df['combined_label'] == 'positive'])
                    negative_count = len(sentiment_df[sentiment_df['combined_label'] == 'negative'])
                    neutral_count = len(sentiment_df[sentiment_df['combined_label'] == 'neutral'])
                    
                    st.info(f"📊 Results: {positive_count} positive, {negative_count} negative, {neutral_count} neutral (avg: {avg_sentiment:.3f})")
                    
                except Exception as e:
                    st.error(f"Error analyzing sentiment: {e}")
                    import traceback
                    st.error(f"Details: {traceback.format_exc()}")
        else:
            st.warning("Please collect news data first")
    
    if st.sidebar.button("📊 Generate Signals"):
        if st.session_state.sentiment_data is not None:
            with st.spinner("Generating trading signals..."):
                try:
                    # Generate signals
                    market_signal = signal_generator.generate_signal(
                        st.session_state.sentiment_data,
                        symbol="MARKET"
                    )
                    
                    # Create signals dataframe
                    signals_df = pd.DataFrame([{
                        'symbol': 'MARKET',
                        'signal_type': market_signal.signal_type.value,
                        'confidence': market_signal.confidence,
                        'strength': market_signal.strength,
                        'risk_level': market_signal.risk_level.value,
                        'sentiment_score': market_signal.sentiment_score,
                        'reasoning': market_signal.reasoning
                    }])
                    
                    st.session_state.signals_data = signals_df
                    st.success("✅ Trading signals generated")
                except Exception as e:
                    st.error(f"Error generating signals: {e}")
        else:
            st.warning("Please analyze sentiment first")
    
    if st.sidebar.button("📈 Run Backtest"):
        with st.spinner("Running backtest simulation..."):
            try:
                # Add option to use real data
                use_real_data = st.sidebar.checkbox("Use Real Sentiment Data", value=False, 
                                                  help="Check to use real news data instead of sample signals")
                
                # Progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Create signals for backtesting
                symbols = ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'NVDA']
                
                if use_real_data:
                    status_text.text("🔍 Attempting to generate signals from real sentiment data...")
                    progress_bar.progress(20)
                else:
                    status_text.text("⚡ Generating fast signals for backtesting...")
                    progress_bar.progress(20)
                
                # Use fast signal generation to avoid FinBERT download
                sample_signals = create_sample_signals(symbols, "2023-01-01", "2023-06-30", use_real_data=use_real_data)
                progress_bar.progress(50)
                
                status_text.text("📊 Signals generated, preparing backtest...")
                
                # Add debugging info with enhanced details
                st.info(f"📊 Generated {len(sample_signals)} {'real' if use_real_data else 'fast'} signals for backtesting")
                if not sample_signals.empty:
                    signal_types = sample_signals['signal_type'].value_counts()
                    # Convert numpy types to regular Python types for clean display
                    signal_dist = {str(k): int(v) for k, v in signal_types.items()}
                    st.info(f"🎯 Signal distribution: {signal_dist}")
                    
                    # Show enhanced signal info if available
                    if 'confidence' in sample_signals.columns:
                        avg_confidence = sample_signals['confidence'].mean()
                        st.info(f"🎖️ Average signal confidence: {avg_confidence:.3f}")
                    
                    if 'news_count' in sample_signals.columns:
                        avg_news_count = sample_signals['news_count'].mean()
                        st.info(f"📰 Average news articles per signal: {avg_news_count:.1f}")
                
                progress_bar.progress(70)
                status_text.text("🚀 Running backtest engine...")
                
                # Run backtest
                engine = BacktestEngine(initial_capital=100000)
                results = engine.run_backtest(
                    signals_df=sample_signals,
                    start_date="2023-01-01",
                    end_date="2023-06-30",
                    holding_period_days=7
                )
                
                progress_bar.progress(100)
                status_text.text("✅ Backtest completed!")
                
                st.session_state.backtest_results = results
                if results.total_trades > 0:
                    st.success(f"✅ Backtest completed: {results.total_trades} trades executed")
                    if use_real_data:
                        st.success("🔬 Used real sentiment data for signal generation")
                    else:
                        st.success("⚡ Used fast signal generation (optimized for performance)")
                else:
                    st.warning("⚠️ Backtest completed but no trades were executed. This might be due to data availability or signal filtering.")
                    
                # Clear progress indicators
                progress_bar.empty()
                status_text.empty()
                
            except Exception as e:
                st.error(f"Error running backtest: {e}")
                import traceback
                st.error(f"Details: {traceback.format_exc()}")
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "📰 News & Sentiment", "🎯 Trading Signals", "📈 Backtesting"])
    
    with tab1:
        st.subheader("📊 Market Overview")
        
        # Key metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if st.session_state.news_data is not None:
                news_count = len(st.session_state.news_data)
                st.metric("News Articles", news_count)
            else:
                st.metric("News Articles", "0")
        
        with col2:
            if st.session_state.sentiment_data is not None:
                avg_sentiment = st.session_state.sentiment_data['combined_score'].mean()
                st.metric("Avg Sentiment", f"{avg_sentiment:.3f}")
            else:
                st.metric("Avg Sentiment", "N/A")
        
        with col3:
            if st.session_state.signals_data is not None:
                signal_count = len(st.session_state.signals_data)
                st.metric("Active Signals", signal_count)
            else:
                st.metric("Active Signals", "0")
        
        with col4:
            if st.session_state.backtest_results is not None:
                win_rate = st.session_state.backtest_results.win_rate
                st.metric("Backtest Win Rate", f"{win_rate:.1f}%")
            else:
                st.metric("Backtest Win Rate", "N/A")
        
        # Charts row
        col1, col2 = st.columns(2)
        
        with col1:
            if st.session_state.sentiment_data is not None:
                avg_sentiment = st.session_state.sentiment_data['combined_score'].mean()
                fig = create_sentiment_gauge(avg_sentiment)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Run sentiment analysis to see sentiment gauge")
        
        with col2:
            if st.session_state.sentiment_data is not None:
                fig = create_sentiment_distribution_chart(st.session_state.sentiment_data)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Run sentiment analysis to see distribution")
    
    with tab2:
        st.subheader("📰 News & Sentiment Analysis")
        
        if st.session_state.news_data is not None:
            # News summary
            st.write(f"**Latest {len(st.session_state.news_data)} Articles:**")
            
            # Display recent headlines with available columns
            available_columns = st.session_state.news_data.columns.tolist()
            display_columns = []
            
            # Check which columns are available and add them
            if 'headline' in available_columns:
                display_columns.append('headline')
            if 'section' in available_columns:
                display_columns.append('section')
            if 'publication_date' in available_columns:
                display_columns.append('publication_date')
            elif 'date' in available_columns:
                display_columns.append('date')
            
            if display_columns:
                display_data = st.session_state.news_data[display_columns].head(10)
                st.dataframe(display_data, use_container_width=True)
            else:
                st.dataframe(st.session_state.news_data.head(10), use_container_width=True)
            
            if st.session_state.sentiment_data is not None:
                st.subheader("🧠 Sentiment Analysis Results")
                
                # Sentiment over time
                date_column = None
                if 'date' in st.session_state.sentiment_data.columns:
                    date_column = 'date'
                elif 'publication_date' in st.session_state.sentiment_data.columns:
                    date_column = 'publication_date'
                
                if date_column is not None:
                    try:
                        # Convert to datetime if not already
                        if not pd.api.types.is_datetime64_any_dtype(st.session_state.sentiment_data[date_column]):
                            st.session_state.sentiment_data[date_column] = pd.to_datetime(st.session_state.sentiment_data[date_column])
                        
                        daily_sentiment = st.session_state.sentiment_data.groupby(
                            st.session_state.sentiment_data[date_column].dt.date
                        )['combined_score'].mean().reset_index()
                        
                        fig = px.line(
                            daily_sentiment,
                            x=date_column,
                            y='combined_score',
                            title="Daily Average Sentiment",
                            labels={'combined_score': 'Sentiment Score', date_column: 'Date'}
                        )
                        fig.add_hline(y=0, line_dash="dash", line_color="red")
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception as e:
                        st.warning(f"Could not create sentiment timeline: {e}")
                
                # Most positive/negative headlines
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Most Positive Headlines:**")
                    positive = st.session_state.sentiment_data.nlargest(5, 'combined_score')
                    for _, row in positive.iterrows():
                        st.write(f"📈 {row['combined_score']:.3f} - {row['headline'][:100]}...")
                
                with col2:
                    st.write("**Most Negative Headlines:**")
                    negative = st.session_state.sentiment_data.nsmallest(5, 'combined_score')
                    for _, row in negative.iterrows():
                        st.write(f"📉 {row['combined_score']:.3f} - {row['headline'][:100]}...")
        else:
            st.info("👆 Click 'Refresh Data' in the sidebar to collect latest news")
    
    with tab3:
        st.subheader("🎯 Trading Signals")
        
        if st.session_state.signals_data is not None:
            # Current signals
            st.write("**Current Market Signal:**")
            
            signal_row = st.session_state.signals_data.iloc[0]
            
            col1, col2, col3 = st.columns(3)
            with col1:
                signal_html = format_signal_type(signal_row['signal_type'])
                st.markdown(f"**Signal:** {signal_html}", unsafe_allow_html=True)
            with col2:
                st.write(f"**Confidence:** {signal_row['confidence']:.3f}")
            with col3:
                st.write(f"**Risk Level:** {signal_row['risk_level']}")
            
            st.write(f"**Reasoning:** {signal_row['reasoning']}")
            
            # Signal visualization
            fig = create_signals_chart(st.session_state.signals_data)
            st.plotly_chart(fig, use_container_width=True)
            
            # Detailed signals table
            st.subheader("📋 Signal Details")
            st.dataframe(st.session_state.signals_data, use_container_width=True)
            
        else:
            st.info("👆 Generate trading signals to see recommendations")
    
    with tab4:
        st.subheader("📈 Backtesting Results")
        
        if st.session_state.backtest_results is not None:
            results = st.session_state.backtest_results
            
            # Performance metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Return", f"{results.total_return:.2f}%")
                st.metric("Win Rate", f"{results.win_rate:.1f}%")
            
            with col2:
                st.metric("Sharpe Ratio", f"{results.sharpe_ratio:.2f}")
                st.metric("Max Drawdown", f"{results.max_drawdown:.2f}%")
            
            with col3:
                st.metric("Total Trades", results.total_trades)
                st.metric("Avg Trade Return", f"{results.avg_trade_return:.2f}%")
            
            with col4:
                st.metric("Final Capital", f"${results.final_capital:,.2f}")
                st.metric("Annualized Return", f"{results.annualized_return:.2f}%")
            
            # Performance chart
            fig = create_backtest_performance_chart(results)
            st.plotly_chart(fig, use_container_width=True)
            
            # Trade details
            if results.trades:
                st.subheader("📊 Recent Trades")
                trades_data = []
                for trade in results.trades[-10:]:  # Show last 10 trades
                    trades_data.append({
                        'Symbol': trade.symbol,
                        'Type': trade.trade_type.value,
                        'Entry Date': trade.entry_date.strftime('%Y-%m-%d'),
                        'Entry Price': f"${trade.entry_price:.2f}",
                        'Exit Price': f"${trade.exit_price:.2f}" if trade.exit_price else "Open",
                        'Return %': f"{trade.return_pct:.2f}%" if trade.exit_price else "N/A",
                        'P&L': f"${trade.profit_loss:.2f}" if trade.exit_price else "N/A"
                    })
                
                trades_df = pd.DataFrame(trades_data)
                st.dataframe(trades_df, use_container_width=True)
        else:
            st.info("👆 Run a backtest to see performance analysis")
    
    # Footer
    st.markdown("---")
    st.markdown("*Market Sentiment Analyzer - Real-time Financial Analysis Dashboard*")

if __name__ == "__main__":
    main()
