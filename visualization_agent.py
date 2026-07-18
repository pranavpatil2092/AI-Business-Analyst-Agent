import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

def recommend_charts(column_types):
    """
    Analyzes detected column types and recommends the best charts to display.
    Returns a list of recommendations, each with a title, chart_type, and suggested columns.
    """
    recs = []
    
    numeric_cols = [c for c, t in column_types.items() if t == "Numeric"]
    categorical_cols = [c for c, t in column_types.items() if t == "Categorical"]
    datetime_cols = [c for c, t in column_types.items() if t == "Datetime"]
    
    # 1. Timeline Trends
    if datetime_cols and numeric_cols:
        for dt_col in datetime_cols:
            for num_col in numeric_cols[:2]:  # Suggest first two numeric columns
                recs.append({
                    "title": f"Trend of {num_col} over {dt_col}",
                    "type": "Line Chart",
                    "x": dt_col,
                    "y": num_col,
                    "reason": "Perfect for tracking performance metrics and revenue changes over time."
                })
                
    # 2. Categorical breakdowns
    if categorical_cols and numeric_cols:
        for cat_col in categorical_cols[:2]:
            for num_col in numeric_cols[:2]:
                recs.append({
                    "title": f"{num_col} by {cat_col}",
                    "type": "Bar Chart",
                    "x": cat_col,
                    "y": num_col,
                    "reason": "Ideal for comparing volume and metric performance across different business segments."
                })
                
    # 3. Share/Proportion distribution
    if categorical_cols:
        for cat_col in categorical_cols[:2]:
            recs.append({
                "title": f"Distribution of {cat_col}",
                "type": "Pie Chart",
                "x": cat_col,
                "y": numeric_cols[0] if numeric_cols else None,
                "reason": "Shows proportion of categories, identifying top contributors."
            })
            
    # 4. Value Distributions
    if numeric_cols:
        for num_col in numeric_cols[:2]:
            recs.append({
                "title": f"Spread of {num_col} (Histogram)",
                "type": "Histogram",
                "x": num_col,
                "reason": "Useful to understand the frequency spread, skewness, and density of numerical data."
            })
            
    # 5. Correlations
    if len(numeric_cols) >= 2:
        recs.append({
            "title": "Relationship Heatmap (Correlations)",
            "type": "Heatmap",
            "reason": "Visualizes how different metrics relate to or impact each other."
        })
        
    return recs

def apply_chart_theme(fig, theme="Dark"):
    """Applies a clean, modern aesthetic theme to Plotly figures."""
    if theme == "Dark":
        bg_color = "rgba(17, 24, 39, 0.0)" # transparent, parent div has card style
        paper_color = "rgba(0,0,0,0)"
        text_color = "#E5E7EB"
        grid_color = "rgba(255, 255, 255, 0.08)"
        color_scheme = px.colors.qualitative.Plotly
    else:
        bg_color = "rgba(255, 255, 255, 0.0)"
        paper_color = "rgba(0,0,0,0)"
        text_color = "#1F2937"
        grid_color = "rgba(0, 0, 0, 0.08)"
        color_scheme = px.colors.qualitative.Safe

    fig.update_layout(
        paper_bgcolor=paper_color,
        plot_bgcolor=bg_color,
        font=dict(family="Plus Jakarta Sans, sans-serif", color=text_color),
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        xaxis=dict(
            gridcolor=grid_color,
            zerolinecolor=grid_color,
            showline=True,
            linecolor=grid_color
        ),
        yaxis=dict(
            gridcolor=grid_color,
            zerolinecolor=grid_color,
            showline=True,
            linecolor=grid_color
        )
    )
    return fig

def create_bar_chart(df, x_col, y_col, color_col=None, aggregate="sum", theme="Dark"):
    """Generates an interactive, aggregated Plotly Bar Chart."""
    # Handle aggregation
    if aggregate and y_col:
        grouped = df.groupby(x_col if not color_col else [x_col, color_col], as_index=False)
        if aggregate == "sum":
            plot_df = grouped[y_col].sum()
        elif aggregate == "mean":
            plot_df = grouped[y_col].mean()
        elif aggregate == "count":
            plot_df = grouped[y_col].count()
        else:
            plot_df = df
    else:
        plot_df = df

    color_seq = px.colors.sequential.Purples if theme == "Dark" else px.colors.sequential.Blues
    fig = px.bar(
        plot_df, 
        x=x_col, 
        y=y_col, 
        color=color_col or x_col,
        color_discrete_sequence=px.colors.qualitative.Pastel if not color_col else px.colors.qualitative.Safe,
        labels={x_col: x_col, y_col: y_col},
        template="plotly_dark" if theme == "Dark" else "plotly_white"
    )
    fig.update_traces(marker_line_width=0, opacity=0.85)
    return apply_chart_theme(fig, theme)

def create_line_chart(df, x_col, y_col, color_col=None, aggregate="sum", theme="Dark"):
    """Generates an interactive Plotly Line Chart for trends."""
    if aggregate and y_col:
        # Group by datetime and other dimensions
        grouped = df.groupby(x_col if not color_col else [x_col, color_col], as_index=False)
        if aggregate == "sum":
            plot_df = grouped[y_col].sum()
        elif aggregate == "mean":
            plot_df = grouped[y_col].mean()
        else:
            plot_df = df
    else:
        plot_df = df
        
    # Sort by X axis (dates)
    plot_df = plot_df.sort_values(x_col)

    fig = px.line(
        plot_df, 
        x=x_col, 
        y=y_col, 
        color=color_col,
        line_shape="linear",
        render_mode="svg",
        template="plotly_dark" if theme == "Dark" else "plotly_white"
    )
    fig.update_traces(line=dict(width=3))
    return apply_chart_theme(fig, theme)

def create_pie_chart(df, names_col, values_col=None, theme="Dark"):
    """Generates an interactive Plotly Pie/Donut Chart."""
    if values_col:
        plot_df = df.groupby(names_col, as_index=False)[values_col].sum()
    else:
        plot_df = df[names_col].value_counts().reset_index()
        plot_df.columns = [names_col, "Count"]
        values_col = "Count"

    fig = px.pie(
        plot_df, 
        names=names_col, 
        values=values_col,
        hole=0.45,
        color_discrete_sequence=px.colors.qualitative.Pastel,
        template="plotly_dark" if theme == "Dark" else "plotly_white"
    )
    fig.update_traces(textposition='inside', textinfo='percent+label', marker=dict(line=dict(color='#000000', width=0)))
    return apply_chart_theme(fig, theme)

def create_histogram(df, x_col, bins=30, theme="Dark"):
    """Generates a distribution plot (Histogram) of numeric values."""
    fig = px.histogram(
        df, 
        x=x_col, 
        nbins=bins,
        color_discrete_sequence=['#818CF8'] if theme == "Dark" else ['#4F46E5'],
        marginal="box", # Adds a box plot above the histogram
        template="plotly_dark" if theme == "Dark" else "plotly_white"
    )
    fig.update_traces(opacity=0.75, marker_line_width=1, marker_line_color="rgba(255,255,255,0.2)" if theme == "Dark" else "rgba(0,0,0,0.2)")
    return apply_chart_theme(fig, theme)

def create_heatmap(df, numeric_cols, theme="Dark"):
    """Generates a Correlation Heatmap matrix."""
    corr_matrix = df[numeric_cols].corr()
    
    # Custom colorscale for dark and light modes
    colorscale = 'RdBu' # Blue represents positive, Red negative
    
    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.index,
        colorscale=colorscale,
        zmin=-1,
        zmax=1,
        text=corr_matrix.values.round(2),
        texttemplate="%{text}",
        hoverongaps=False
    ))
    
    fig.update_layout(
        title="Correlation Matrix",
        template="plotly_dark" if theme == "Dark" else "plotly_white"
    )
    return apply_chart_theme(fig, theme)
