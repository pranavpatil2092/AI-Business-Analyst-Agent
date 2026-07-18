from utils import query_llm
import pandas as pd
import json

def prepare_data_summary(df, column_types, summary_stats, mappings):
    """Prepares a concise textual summary of the dataset for the LLM prompt."""
    summary = {
        "dataset_shape": {
            "rows": len(df),
            "columns": len(df.columns)
        },
        "mappings_configured": mappings,
        "key_metrics": {},
        "categorical_breakdowns": {},
        "numeric_summaries": {}
    }

    # Add business KPI details if mapped
    sales_col = mappings.get("sales")
    profit_col = mappings.get("profit")
    product_col = mappings.get("product")
    region_col = mappings.get("region")
    date_col = mappings.get("date")

    if sales_col and sales_col in df.columns:
        summary["key_metrics"]["total_sales"] = float(df[sales_col].sum())
        summary["key_metrics"]["average_sales"] = float(df[sales_col].mean())
    if profit_col and profit_col in df.columns:
        summary["key_metrics"]["total_profit"] = float(df[profit_col].sum())
        if sales_col and sales_col in df.columns and df[sales_col].sum() > 0:
            summary["key_metrics"]["profit_margin_pct"] = float(df[profit_col].sum() / df[sales_col].sum()) * 100

    # Add top performing dimensions if columns mapped
    if product_col and product_col in df.columns:
        val_col = sales_col if sales_col else df.columns[0]
        top_prods = df.groupby(product_col)[val_col].sum().sort_values(ascending=False).head(5)
        summary["categorical_breakdowns"]["top_products"] = {str(k): float(v) for k, v in top_prods.items()}

    if region_col and region_col in df.columns:
        val_col = sales_col if sales_col else df.columns[0]
        top_regions = df.groupby(region_col)[val_col].sum().sort_values(ascending=False).head(5)
        summary["categorical_breakdowns"]["top_regions"] = {str(k): float(v) for k, v in top_regions.items()}

    # Populate basic numeric summaries
    for col, stat in summary_stats.items():
        if stat["type"] == "Numeric" and col not in [sales_col, profit_col]:
            summary["numeric_summaries"][col] = {
                "mean": stat.get("mean"),
                "min": stat.get("min"),
                "max": stat.get("max"),
                "outliers_count": stat.get("outliers_count")
            }
        elif stat["type"] == "Categorical" and col not in [product_col, region_col]:
            summary["categorical_breakdowns"][col] = {
                "top_value": stat.get("top_value"),
                "unique_values_count": stat.get("unique_count")
            }

    return summary

def generate_business_insights(df, column_types, summary_stats, mappings, api_choice="Groq"):
    """
    Calls LLM to generate full executive summary, key findings, and profitability/customer trends.
    """
    data_summary = prepare_data_summary(df, column_types, summary_stats, mappings)
    
    system_instruction = (
        "You are an elite Business Intelligence Analyst and Strategic Consultant. "
        "Your task is to analyze the statistical summary of a business dataset and "
        "generate clear, executive-ready, highly actionable insights. "
        "Use modern, professional business terminology. Structure your response clearly in Markdown. "
        "Avoid raw JSON or data dumps. Highlight key facts and numbers using bold text."
    )

    prompt = f"""
    Here is a statistical summary of our business dataset:
    {json.dumps(data_summary, indent=2)}

    Please generate a structured business intelligence report. You must include the following sections:
    
    1. **Executive Summary**: A high-level overview (1-2 paragraphs) of what the data represents, the overall health of the business (revenue, margin, performance), and the general trajectory.
    
    2. **Key Findings & Performance Breakdown**:
       - **Top Performing Products/Segments**: Analyze product-level sales and profit contribution. Which items drive the business?
       - **Geographic/Regional Analysis**: Analyze sales by region. Which territories are thriving, and which are underperforming?
       - **Revenue & Profitability Trends**: Discuss total volumes, average transactions, margins, and potential anomalies or outliers (mention how many outliers were detected and what they imply).
       
    3. **Actionable Recommendations & Next Steps**:
       - Provide at least 4 specific, strategic business recommendations.
       - Recommendations should cover:
         - Improving sales for underperforming products/regions.
         - Inventory management or operational optimizations (using product performance data).
         - High-value marketing opportunities or customer segmentation strategies.
         
    Format the output beautifully with clear titles, bullet points, and appropriate Markdown formatting.
    """

    try:
        insights = query_llm(prompt, system_instruction=system_instruction, json_mode=False, api_choice=api_choice)
        return insights
    except Exception as e:
        return f"### Error Generating Insights\n\nFailed to contact the AI model. Details: {e}"
