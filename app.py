import streamlit as st
import pandas as pd
import numpy as np
import io
import os
from dotenv import load_dotenv

# Import internal agents
from utils import apply_custom_css, query_llm, get_api_key
from analysis_agent import (
    detect_column_types,
    generate_summary_statistics,
    detect_anomalies_iqr,
    identify_missing_and_duplicates,
    detect_correlations
)
from visualization_agent import (
    recommend_charts,
    create_bar_chart,
    create_line_chart,
    create_pie_chart,
    create_histogram,
    create_heatmap
)
from insight_agent import generate_business_insights
from query_agent import run_natural_language_query
from forecast_agent import run_sales_forecast
from report_agent import generate_pdf_report, generate_excel_export

# Page configurations
st.set_page_config(
    page_title="AI Business Analytics Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session State variables
if "df" not in st.session_state:
    st.session_state["df"] = None
if "filename" not in st.session_state:
    st.session_state["filename"] = None
if "column_types" not in st.session_state:
    st.session_state["column_types"] = {}
if "summary_stats" not in st.session_state:
    st.session_state["summary_stats"] = {}
if "anomalies" not in st.session_state:
    st.session_state["anomalies"] = []
if "correlations" not in st.session_state:
    st.session_state["correlations"] = []
if "quality_report" not in st.session_state:
    st.session_state["quality_report"] = {}
if "mappings" not in st.session_state:
    st.session_state["mappings"] = {}
if "ai_insights" not in st.session_state:
    st.session_state["ai_insights"] = None
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# Load environment variables
load_dotenv()

# Apply CSS Theme styling
if "theme" not in st.session_state:
    st.session_state["theme"] = "Dark"

apply_custom_css()

def load_mock_data():
    """Generates and loads a high-quality mock sales dataset for quick testing."""
    np.random.seed(42)
    periods = 24
    dates = pd.date_range(start="2024-01-01", periods=periods, freq="ME")
    
    categories = ["Electronics", "Furniture", "Office Supplies", "Apparel"]
    regions = ["North", "South", "East", "West"]
    products = {
        "Electronics": ["Pro Laptop", "Smart Watch", "Wireless Earbuds", "4K Monitor"],
        "Furniture": ["Ergonomic Chair", "Standing Desk", "Bookshelf", "Sofa Bed"],
        "Office Supplies": ["Notebook Pack", "Gel Pen Set", "Whiteboard", "Desk Organizer"],
        "Apparel": ["Leather Jacket", "Running Shoes", "Woolen Sweater", "Sports Cap"]
    }
    
    data = []
    # Generate 1000 sales transactions
    for i in range(1000):
        date = pd.Timestamp(np.random.choice(dates))
        # Add some trend and seasonality
        month_idx = (date.year - 2024) * 12 + date.month
        trend_factor = 1.0 + (month_idx * 0.02) # 2% growth per month
        season_factor = 1.3 if date.month in [11, 12] else 0.9 if date.month in [1, 2] else 1.0
        
        category = np.random.choice(categories)
        product = np.random.choice(products[category])
        region = np.random.choice(regions)
        
        # Base prices
        base_price = 1500 if product == "Pro Laptop" else 350 if product == "Standing Desk" else 150 if product == "Ergonomic Chair" else 80
        quantity = np.random.choice([1, 2, 3, 4, 5], p=[0.4, 0.3, 0.15, 0.1, 0.05])
        
        sales = base_price * quantity * trend_factor * season_factor * np.random.uniform(0.9, 1.1)
        # Random profit margin between 15% and 45%
        profit_margin = np.random.uniform(0.15, 0.45)
        # 2% chance of return (negative profit)
        if np.random.rand() < 0.02:
            profit = -sales * 0.5
        else:
            profit = sales * profit_margin
            
        data.append({
            "TransactionID": f"TXN-{10000+i}",
            "Date": date,
            "Category": category,
            "Product": product,
            "Region": region,
            "Quantity": quantity,
            "Sales": round(sales, 2),
            "Profit": round(profit, 2)
        })
        
    df = pd.DataFrame(data)
    st.session_state["df"] = df
    st.session_state["filename"] = "mock_sales_data.csv"
    st.session_state["ai_insights"] = None
    st.session_state["chat_history"] = []
    run_auto_analysis(df)
    st.success("Mock Sales Dataset loaded successfully!")

def run_auto_analysis(df):
    """Executes the data analysis pipeline on the loaded dataset."""
    with st.spinner("Analyzing dataset columns and profiling data..."):
        column_types = detect_column_types(df)
        st.session_state["column_types"] = column_types
        st.session_state["summary_stats"] = generate_summary_statistics(df, column_types)
        st.session_state["anomalies"] = detect_anomalies_iqr(df, column_types)
        st.session_state["quality_report"] = identify_missing_and_duplicates(df)
        st.session_state["correlations"] = detect_correlations(df, column_types)
        
        # Initialize default column mappings
        mappings = {}
        for col, col_type in column_types.items():
            col_lower = col.lower()
            if col_type == "Datetime" and "date" not in mappings:
                mappings["date"] = col
            elif col_type == "Numeric":
                if any(kw in col_lower for kw in ["sales", "revenue", "turnover", "amount"]) and "sales" not in mappings:
                    mappings["sales"] = col
                elif any(kw in col_lower for kw in ["profit", "margin", "gain"]) and "profit" not in mappings:
                    mappings["profit"] = col
            elif col_type == "Categorical" or col_type == "Text/ID":
                if any(kw in col_lower for kw in ["product", "item", "sku", "goods"]) and "product" not in mappings:
                    mappings["product"] = col
                elif any(kw in col_lower for kw in ["region", "country", "territory", "city", "state", "zone"]) and "region" not in mappings:
                    mappings["region"] = col
                    
        # Fallbacks if auto-detection was partial
        num_cols = [c for c, t in column_types.items() if t == "Numeric"]
        cat_cols = [c for c, t in column_types.items() if t == "Categorical"]
        dt_cols = [c for c, t in column_types.items() if t == "Datetime"]
        
        if "date" not in mappings and dt_cols:
            mappings["date"] = dt_cols[0]
        if "sales" not in mappings and num_cols:
            mappings["sales"] = num_cols[0]
        if "profit" not in mappings and len(num_cols) > 1:
            mappings["profit"] = num_cols[1]
        if "product" not in mappings and cat_cols:
            mappings["product"] = cat_cols[0]
        if "region" not in mappings and len(cat_cols) > 1:
            mappings["region"] = cat_cols[1]
            
        st.session_state["mappings"] = mappings

# Sidebar controls
with st.sidebar:
    st.image("https://img.icons8.com/nolan/96/combo-chart.png", width=64)
    st.title("Settings & Controls")
    
    # 1. UI Theme Switcher
    theme = st.selectbox("UI Theme Mode", ["Dark", "Light"], index=0)
    if theme != st.session_state["theme"]:
        st.session_state["theme"] = theme
        st.rerun()
        
    st.markdown("---")
    
    # 2. LLM Provider Configurations
    st.subheader("AI Agent Core Configuration")
    api_choice = st.selectbox("LLM API Provider", ["Groq", "Gemini", "OpenAI"], index=0)
    
    # Text input for manual API key overriding
    api_key_override = st.text_input(
        f"{api_choice} API Key (Override)",
        type="password",
        help="Leave blank to use the pre-configured system key if available."
    )
    if api_key_override:
        st.session_state[f"{api_choice.lower()}_api_key"] = api_key_override
        
    # Model select based on choice
    if api_choice == "Groq":
        model_name = st.selectbox("Model", ["llama-3.3-70b-versatile", "mixtral-8x7b-32768", "llama-3.1-8b-instant"])
    elif api_choice == "Gemini":
        model_name = st.selectbox("Model", ["gemini-1.5-flash", "gemini-1.5-pro"])
    else:
        model_name = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"])
        
    st.markdown("---")
    
    # 3. File Upload Widget
    st.subheader("Data Upload Center")
    uploaded_file = st.file_uploader(
        "Upload Business Dataset",
        type=["csv", "xlsx", "xls"],
        help="Upload CSV or Excel file containing transaction, sales, or product logs."
    )
    
    if uploaded_file is not None:
        if uploaded_file.name != st.session_state["filename"]:
            try:
                # Handle CSV
                if uploaded_file.name.endswith(".csv"):
                    # Try common encodings
                    for encoding in ["utf-8", "latin1", "iso-8859-1"]:
                        try:
                            df = pd.read_csv(uploaded_file, encoding=encoding)
                            break
                        except Exception:
                            continue
                # Handle Excel
                else:
                    df = pd.read_excel(uploaded_file)
                    
                if df.empty:
                    st.error("Uploaded file is empty.")
                else:
                    st.session_state["df"] = df
                    st.session_state["filename"] = uploaded_file.name
                    st.session_state["ai_insights"] = None
                    st.session_state["chat_history"] = []
                    run_auto_analysis(df)
                    st.success(f"Loaded: {uploaded_file.name}")
            except Exception as e:
                st.error(f"Failed to read file: {e}")
                
    # Direct button to load mock data
    if st.session_state["df"] is None:
        st.markdown("**No data loaded yet?** Try our prebuilt sales data:")
        if st.button("🚀 Load Sample Sales Data", use_container_width=True):
            load_mock_data()
            st.rerun()

# ----------------- MAIN AREA IMPLEMENTATION -----------------
df = st.session_state["df"]

if df is None:
    # Rich Modern Welcome Screen
    st.markdown("<h1 style='text-align: center; margin-top: 50px;'>📊 AI-Powered Business Analytics Agent</h1>", unsafe_allow_html=True)
    st.markdown(
        "<p style='text-align: center; font-size: 1.2rem; color: #9CA3AF; max-width: 800px; margin: 0 auto 30px auto;'>"
        "Unlock immediate insights, interactive visualizations, machine learning forecasts, and conversational "
        "data querying from your business datasets in seconds. Get started by uploading a file or loading sample data."
        "</p>", 
        unsafe_allow_html=True
    )
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div class='metric-card' style='text-align: center; height: 100%;'>
                <h3 style='color: #6366F1;'>🔍 1. Auto Profiling</h3>
                <p style='color: #9CA3AF; font-size: 0.95rem;'>Upload CSV/Excel logs. The agent instantly determines types, missing metrics, and highlights data anomalies via IQR.</p>
            </div>
            """, unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            """
            <div class='metric-card' style='text-align: center; height: 100%;'>
                <h3 style='color: #10B981;'>🤖 2. Conversational BI</h3>
                <p style='color: #9CA3AF; font-size: 0.95rem;'>Ask queries in normal business language. The NLQ Agent generates secure Pandas code, executes it locally, and explains outcomes.</p>
            </div>
            """, unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            """
            <div class='metric-card' style='text-align: center; height: 100%;'>
                <h3 style='color: #F59E0B;'>📈 3. ML Forecasting</h3>
                <p style='color: #9CA3AF; font-size: 0.95rem;'>Predict sales, revenue, and key quantities for the next 3-6 months with built-in Ridge regressors and confidence limits.</p>
            </div>
            """, unsafe_allow_html=True
        )
else:
    # We have data! Let's display the interactive dashboard
    st.title(f"📊 Business Dashboard: {st.session_state['filename']}")
    
    # Configure Column Mappings in expander
    with st.expander("🛠️ Column Mapping Configurations", expanded=False):
        st.info("Verify or adjust mappings to ensure metrics, forecasts, and AI analysis run on the correct data columns.")
        mappings = st.session_state["mappings"]
        col_types = st.session_state["column_types"]
        
        all_cols = list(df.columns)
        num_cols = [c for c, t in col_types.items() if t == "Numeric"]
        cat_cols = [c for c, t in col_types.items() if t == "Categorical" or t == "Text/ID"]
        dt_cols = [c for c, t in col_types.items() if t == "Datetime"]
        
        col_a, col_b, col_c, col_d, col_e = st.columns(5)
        with col_a:
            mappings["sales"] = st.selectbox("Sales/Revenue (Numeric)", num_cols, index=num_cols.index(mappings["sales"]) if mappings.get("sales") in num_cols else 0)
        with col_b:
            mappings["profit"] = st.selectbox("Profit (Numeric)", num_cols, index=num_cols.index(mappings["profit"]) if mappings.get("profit") in num_cols else 0)
        with col_c:
            mappings["date"] = st.selectbox("Timeline Date (Datetime)", all_cols, index=all_cols.index(mappings["date"]) if mappings.get("date") in all_cols else 0)
        with col_d:
            mappings["product"] = st.selectbox("Product/Item (Categorical)", cat_cols, index=cat_cols.index(mappings["product"]) if mappings.get("product") in cat_cols else 0)
        with col_e:
            mappings["region"] = st.selectbox("Region/Country (Categorical)", cat_cols, index=cat_cols.index(mappings["region"]) if mappings.get("region") in cat_cols else 0)
            
        st.session_state["mappings"] = mappings

    # Top KPI Metrics Cards Row
    sales_col = mappings.get("sales")
    profit_col = mappings.get("profit")
    date_col = mappings.get("date")
    product_col = mappings.get("product")
    region_col = mappings.get("region")

    total_sales = df[sales_col].sum() if sales_col and sales_col in df.columns else 0.0
    total_profit = df[profit_col].sum() if profit_col and profit_col in df.columns else 0.0
    margin = (total_profit / total_sales * 100) if total_sales > 0 else 0.0
    
    top_product = "N/A"
    if product_col and product_col in df.columns and sales_col and sales_col in df.columns:
        top_product = df.groupby(product_col)[sales_col].sum().idxmax()
        # Truncate
        if len(str(top_product)) > 15:
            top_product = str(top_product)[:13] + ".."

    quality_rep = st.session_state["quality_report"]
    anom_count = len(st.session_state["anomalies"])
    missing_count = sum(info["count"] for info in quality_rep.get("missing_values", {}).values())

    kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)
    with kpi_col1:
        st.markdown(
            f"""
            <div class='metric-card'>
                <div class='metric-label'>Total Sales</div>
                <div class='metric-value'>${total_sales:,.2f}</div>
                <div class='metric-delta positive'>↑ Volume Mapped</div>
            </div>
            """, unsafe_allow_html=True
        )
    with kpi_col2:
        st.markdown(
            f"""
            <div class='metric-card'>
                <div class='metric-label'>Total Profit</div>
                <div class='metric-value'>${total_profit:,.2f}</div>
                <div class='metric-delta {"positive" if total_profit >= 0 else "negative"}'>
                    {"↑ Positive" if total_profit >= 0 else "↓ Loss Net"}
                </div>
            </div>
            """, unsafe_allow_html=True
        )
    with kpi_col3:
        st.markdown(
            f"""
            <div class='metric-card'>
                <div class='metric-label'>Profit Margin</div>
                <div class='metric-value'>{margin:.1f}%</div>
                <div class='metric-delta positive'>Net Efficiency</div>
            </div>
            """, unsafe_allow_html=True
        )
    with kpi_col4:
        st.markdown(
            f"""
            <div class='metric-card'>
                <div class='metric-label'>Top Product</div>
                <div class='metric-value'>{top_product}</div>
                <div class='metric-delta positive'>By Sales Value</div>
            </div>
            """, unsafe_allow_html=True
        )
    with kpi_col5:
        st.markdown(
            f"""
            <div class='metric-card'>
                <div class='metric-label'>Data Issues</div>
                <div class='metric-value'>{anom_count + missing_count}</div>
                <div class='metric-delta negative'>
                    {anom_count} Outliers | {missing_count} Missing
                </div>
            </div>
            """, unsafe_allow_html=True
        )

    # Tabs selection
    tab_dash, tab_profile, tab_ai, tab_viz, tab_fore, tab_chat, tab_export = st.tabs([
        "📈 Executive Dashboard",
        "🔍 Data Profile & Quality",
        "🤖 AI Business Insights",
        "📊 Interactive Charts",
        "🔮 Time Series Forecasting",
        "💬 Chat with Data (NLQ)",
        "📥 Download Reports"
    ])

    # ----------------- TAB 1: EXECUTIVE DASHBOARD -----------------
    with tab_dash:
        st.subheader("Company Executive Overview")
        dash_col1, dash_col2 = st.columns([3, 2])
        
        with dash_col1:
            # Main chart: monthly sales trend
            if date_col and sales_col and date_col in df.columns and sales_col in df.columns:
                try:
                    df_trend = df.copy()
                    df_trend[date_col] = pd.to_datetime(df_trend[date_col])
                    fig = create_line_chart(df_trend, date_col, sales_col, aggregate="sum", theme=st.session_state["theme"])
                    fig.update_layout(title="Monthly Performance Timeline", height=320)
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"Failed to plot timeline: {e}")
            else:
                st.info("Please map Datetime and Sales columns in configuration to see timeline.")
                
        with dash_col2:
            # Category breakdown (Pie)
            if product_col and sales_col and product_col in df.columns and sales_col in df.columns:
                try:
                    fig = create_pie_chart(df, product_col, sales_col, theme=st.session_state["theme"])
                    fig.update_layout(title="Sales Contribution by Segment", height=320)
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"Failed to plot segments: {e}")
            else:
                st.info("Map Categorical product and Sales column to see category distributions.")
                
        st.markdown("---")
        st.subheader("Quick AI Executive Summary Snippet")
        
        # Display the top part of AI insights or generate a quick one
        if st.session_state["ai_insights"] is None:
            st.info("Go to the 'AI Business Insights' tab to trigger complete automated report generation.")
        else:
            # Display first 600 characters as a summary
            st.markdown(st.session_state["ai_insights"][:800] + "...\n\n*(Full report available in AI Business Insights tab)*")

    # ----------------- TAB 2: DATA PROFILE & QUALITY -----------------
    with tab_profile:
        st.subheader("Automated Data Profiling Report")
        
        # Shape & Quality Overview
        st.markdown(f"**Dataset Shape:** `{df.shape[0]}` rows and `{df.shape[1]}` columns.")
        
        qual_col1, qual_col2 = st.columns(2)
        with qual_col1:
            st.markdown("#### Quality Issues")
            st.markdown(f"- **Duplicate Rows:** `{quality_rep['duplicate_rows']}`")
            if quality_rep["missing_values"]:
                st.markdown("- **Columns with Missing Values:**")
                for col, info in quality_rep["missing_values"].items():
                    st.markdown(f"  - `{col}`: {info['count']} missing ({info['pct']:.1f}%)")
            else:
                st.markdown("- **Missing Values:** None detected! Perfect data integrity.")
                
        with qual_col2:
            st.markdown("#### Column Classifications")
            type_df = pd.DataFrame(list(st.session_state["column_types"].items()), columns=["Column", "Inferred Type"])
            st.dataframe(type_df, use_container_width=True, hide_index=True)
            
        st.markdown("---")
        
        # Detailed Column Statistics
        st.subheader("Statistical Profiles")
        prof_tabs = st.tabs(["Numeric Columns", "Categorical Columns", "Raw Data Preview"])
        
        with prof_tabs[0]:
            num_stats = {k: v for k, v in st.session_state["summary_stats"].items() if v["type"] == "Numeric"}
            if num_stats:
                stat_df = pd.DataFrame(num_stats).T
                # Clean columns to display
                cols_to_disp = ["missing_count", "unique_count", "mean", "median", "std", "min", "max", "outliers_count"]
                st.dataframe(stat_df[cols_to_disp].style.format(precision=2), use_container_width=True)
            else:
                st.info("No numeric columns detected.")
                
        with prof_tabs[1]:
            cat_stats = {k: v for k, v in st.session_state["summary_stats"].items() if v["type"] == "Categorical"}
            if cat_stats:
                for col, info in cat_stats.items():
                    with st.expander(f"📊 Column: {col} (Top: {info.get('top_value')})"):
                        st.markdown(f"**Unique Categories:** {info['unique_count']} | **Missing Value Counts:** {info['missing_count']}")
                        st.markdown("**Top Category Frequencies (Distribution):**")
                        # Format distribution as progress bar or table
                        dist_df = pd.DataFrame(list(info["distribution"].items()), columns=["Category", "Percentage (%)"])
                        st.dataframe(dist_df, use_container_width=True, hide_index=True)
            else:
                st.info("No categorical columns detected.")
                
        with prof_tabs[2]:
            st.dataframe(df.head(100), use_container_width=True)

        st.markdown("---")
        
        # Anomalies / Outliers Section
        st.subheader("Detected Outliers / Anomalies (IQR Method)")
        anoms = st.session_state["anomalies"]
        if anoms:
            st.warning(f"Detected {len(anoms)} numerical records lying outside statistical bounds (Q1 - 1.5*IQR or Q3 + 1.5*IQR).")
            anoms_df = pd.DataFrame(anoms)[["Index", "Column", "Value", "Reason"]]
            st.dataframe(anoms_df.head(150), use_container_width=True, hide_index=True) # display top 150
        else:
            st.success("No outliers detected in the numeric columns!")

    # ----------------- TAB 3: AI BUSINESS INSIGHTS -----------------
    with tab_ai:
        st.subheader("AI Automated Executive Analysis")
        
        if st.button("🤖 Generate Full AI Business Insights Report", type="primary", use_container_width=True):
            with st.spinner("Analyzing stats & formulating business report using AI..."):
                try:
                    insights = generate_business_insights(
                        df, 
                        st.session_state["column_types"], 
                        st.session_state["summary_stats"], 
                        st.session_state["mappings"],
                        api_choice=api_choice
                    )
                    st.session_state["ai_insights"] = insights
                except Exception as e:
                    st.error(f"Failed to generate insights: {e}")
                    
        if st.session_state["ai_insights"] is not None:
            st.markdown(st.session_state["ai_insights"])
        else:
            st.info("Click the button above to trigger the AI Business Analysis Agent.")

    # ----------------- TAB 4: INTERACTIVE CHARTS -----------------
    with tab_viz:
        st.subheader("Visualization Hub & Recommender")
        
        # Recommendations list
        recs = recommend_charts(st.session_state["column_types"])
        
        st.markdown("#### Recommended Charts")
        col_rec1, col_rec2 = st.columns(2)
        with col_rec1:
            for idx, rec in enumerate(recs[:len(recs)//2]):
                st.markdown(f"💡 **{rec['title']}** ({rec['type']})  \n*{rec['reason']}*")
        with col_rec2:
            for idx, rec in enumerate(recs[len(recs)//2:]):
                st.markdown(f"💡 **{rec['title']}** ({rec['type']})  \n*{rec['reason']}*")
                
        st.markdown("---")
        st.subheader("Custom Interactive Chart Builder")
        
        viz_cols = list(df.columns)
        
        col_v1, col_v2, col_v3, col_v4 = st.columns(4)
        with col_v1:
            chart_type = st.selectbox("Chart Type", ["Bar Chart", "Line Chart", "Pie Chart", "Histogram", "Correlation Heatmap"])
        with col_v2:
            x_axis = st.selectbox("X Axis (Variables)", viz_cols, index=viz_cols.index(sales_col) if sales_col in viz_cols else 0)
        with col_v3:
            y_axis = st.selectbox("Y Axis (Values, optional)", [None] + viz_cols, index=viz_cols.index(profit_col)+1 if profit_col in viz_cols else 0)
        with col_v4:
            group_col = st.selectbox("Group By / Color (optional)", [None] + viz_cols, index=0)
            
        agg_choice = st.selectbox("Aggregation Strategy (for Bar/Line charts)", ["sum", "mean", "count", "none"], index=0)
        
        # Generate custom Plotly chart
        try:
            fig = None
            if chart_type == "Bar Chart":
                fig = create_bar_chart(df, x_axis, y_axis, group_col, aggregate=agg_choice, theme=st.session_state["theme"])
            elif chart_type == "Line Chart":
                fig = create_line_chart(df, x_axis, y_axis, group_col, aggregate=agg_choice, theme=st.session_state["theme"])
            elif chart_type == "Pie Chart":
                fig = create_pie_chart(df, x_axis, y_axis, theme=st.session_state["theme"])
            elif chart_type == "Histogram":
                bins = st.slider("Histogram Bins", 5, 100, 30)
                fig = create_histogram(df, x_axis, bins=bins, theme=st.session_state["theme"])
            elif chart_type == "Correlation Heatmap":
                num_cols = [c for c, t in st.session_state["column_types"].items() if t == "Numeric"]
                if len(num_cols) >= 2:
                    fig = create_heatmap(df, num_cols, theme=st.session_state["theme"])
                else:
                    st.error("Need at least 2 numeric columns for Heatmap.")
                    
            if fig:
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Error drawing selected chart: {e}")

    # ----------------- TAB 5: SALES FORECASTING -----------------
    with tab_fore:
        st.subheader("Predict Future Performance via ML")
        
        if not date_col or not sales_col:
            st.error("Forecasting requires both a Datetime timeline column and a Numeric Sales/Revenue target column.")
        else:
            fore_months = st.slider("Forecast Horizon (Months)", 3, 12, 6)
            
            if st.button("🔮 Train Forecasting Model & Generate Predictions", type="primary", use_container_width=True):
                try:
                    ts_display, forecast_df, fig = run_sales_forecast(df, date_col, sales_col, forecast_months=fore_months)
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Store forecast in session state to enable PDF downloads
                    st.session_state["forecast_df"] = forecast_df
                    
                    st.subheader("Forecast Estimates Details")
                    st.dataframe(
                        forecast_df.style.format({
                            "Forecast": "${:,.2f}",
                            "Lower_CI": "${:,.2f}",
                            "Upper_CI": "${:,.2f}"
                        }),
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(f"Forecasting Failed: {e}")

    # ----------------- TAB 6: ASK AI (NLQ CHAT) -----------------
    with tab_chat:
        st.subheader("Ask the AI Agent Questions About Your Data")
        st.markdown(
            "Type your analytical question in plain language below. "
            "The agent will automatically translate it to secure python pandas commands, "
            "compute the results locally, and present them in styled charts/tables with an explanation."
        )
        
        # Suggested prompts
        st.markdown("**Suggested questions:**")
        sug_col1, sug_col2 = st.columns(2)
        with sug_col1:
            if st.button("💡 Which product generated the highest revenue?", use_container_width=True):
                st.session_state["custom_query_input"] = "Which product generated the highest revenue?"
            if st.button("💡 Which region had the highest sales?", use_container_width=True):
                st.session_state["custom_query_input"] = "Which region had the highest sales?"
        with sug_col2:
            if st.button("💡 What is the monthly sales trend?", use_container_width=True):
                st.session_state["custom_query_input"] = "What is the monthly sales trend?"
            if st.button("💡 Show profit analysis by category.", use_container_width=True):
                st.session_state["custom_query_input"] = "Show profit analysis by category."

        # Bind value to session state to support suggested clicks
        if "custom_query_input" not in st.session_state:
            st.session_state["custom_query_input"] = ""

        # Chat inputs
        chat_query = st.text_input("Ask a question about the dataset:", value=st.session_state["custom_query_input"], key="query_input_box")
        
        # Keep track if user pressed suggestions
        if chat_query:
            # Reset query box session state to avoid sticky value
            st.session_state["custom_query_input"] = ""
            
            with st.spinner("Processing natural language query..."):
                resp = run_natural_language_query(df, chat_query, st.session_state["column_types"], api_choice=api_choice)
                
                # Append to history
                st.session_state["chat_history"].append({
                    "question": chat_query,
                    "answer": resp["answer"],
                    "code": resp["code"],
                    "success": resp["success"],
                    "raw_result": resp.get("raw_result")
                })
                
        # Display chat history (newest first)
        for chat in reversed(st.session_state["chat_history"]):
            st.markdown(f"👤 **Question:** {chat['question']}")
            
            with st.container():
                st.markdown("<div class='chat-response'>", unsafe_allow_html=True)
                st.markdown(f"🤖 **Answer:** {chat['answer']}")
                
                # If result was a dataframe/series display it nicely
                if chat["success"] and isinstance(chat["raw_result"], (pd.DataFrame, pd.Series)):
                    st.dataframe(chat["raw_result"])
                elif chat["success"] and chat["raw_result"] is not None:
                    st.code(f"Result: {chat['raw_result']}")
                    
                # Collapsible code
                with st.expander("🛠️ View Agent Query Code"):
                    st.code(chat["code"], language="python")
                st.markdown("</div>", unsafe_allow_html=True)
                st.markdown("---")

    # ----------------- TAB 7: EXPORT HUB -----------------
    with tab_export:
        st.subheader("Export Business Intelligence Assets")
        st.markdown(
            "Download your results in standard business formats. "
            "The generated reports will contain detailed data statistics, anomaly profiles, "
            "AI-generated executive findings, and forecasts."
        )
        
        exp_col1, exp_col2 = st.columns(2)
        
        with exp_col1:
            st.markdown("#### Executive PDF Business Report")
            st.markdown("Generates a print-ready executive summary PDF complete with styled headers, data profiling matrices, and static visualizations.")
            
            if st.session_state["ai_insights"] is None:
                st.warning("⚠️ Please generate the AI Business Insights Report (in Tab 3) first to include insights in the PDF.")
            
            if st.button("📄 Generate and Download PDF Report", use_container_width=True):
                with st.spinner("Compiling PDF report..."):
                    try:
                        forecast_df = st.session_state.get("forecast_df")
                        pdf_bytes = generate_pdf_report(
                            df, 
                            st.session_state["column_types"], 
                            st.session_state["summary_stats"], 
                            st.session_state["ai_insights"] or "AI insights not generated. Please generate in Tab 3.",
                            forecast_df=forecast_df,
                            mappings=st.session_state["mappings"]
                        )
                        st.download_button(
                            label="📥 Download Executive PDF",
                            data=pdf_bytes,
                            file_name=f"Executive_Business_Report_{st.session_state['filename'][:-4]}.pdf",
                            mime="application/pdf",
                            use_container_width=True
                        )
                    except Exception as e:
                        st.error(f"PDF compilation failed: {e}")
                        
        with exp_col2:
            st.markdown("#### Structured Excel Spreadsheet")
            st.markdown("Export parsed statistics, detected anomaly details, forecasting lists, and clean raw data sheets to a styled Microsoft Excel workbook.")
            
            if st.button("🟢 Generate and Download Excel Export", use_container_width=True):
                with st.spinner("Writing Excel workbook sheets..."):
                    try:
                        forecast_df = st.session_state.get("forecast_df")
                        excel_bytes = generate_excel_export(
                            df, 
                            st.session_state["summary_stats"], 
                            st.session_state["anomalies"],
                            forecast_df=forecast_df
                        )
                        st.download_button(
                            label="📥 Download Excel Workbook",
                            data=excel_bytes,
                            file_name=f"Structured_Analytics_Export_{st.session_state['filename'][:-4]}.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            use_container_width=True
                        )
                    except Exception as e:
                        st.error(f"Excel generation failed: {e}")
