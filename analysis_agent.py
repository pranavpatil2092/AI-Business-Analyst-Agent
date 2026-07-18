import pandas as pd
import numpy as np

def detect_column_types(df):
    """
    Automatically detects column types: Numeric, Categorical, Datetime, Boolean, or Text/ID.
    Attempts datetime parsing for date-like object columns.
    """
    column_types = {}
    total_rows = len(df)
    
    if total_rows == 0:
        return column_types

    for col in df.columns:
        # Check if already datetime
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            column_types[col] = "Datetime"
            continue
            
        # Try converting objects/strings containing 'date', 'time' or string dates to datetime
        col_lower = col.lower()
        if df[col].dtype == 'object' or isinstance(df[col].dtype, pd.CategoricalDtype):
            # Sample non-null values to test datetime conversion
            non_null_samples = df[col].dropna().head(10).astype(str)
            is_date_name = any(kw in col_lower for kw in ['date', 'time', 'timestamp', 'dt', 'period', 'year_month'])
            
            if is_date_name or len(non_null_samples) > 0:
                try:
                    # Test parse
                    pd.to_datetime(non_null_samples, errors='raise')
                    # If succeeds, attempt full conversion
                    df[col] = pd.to_datetime(df[col], errors='coerce')
                    column_types[col] = "Datetime"
                    continue
                except (ValueError, TypeError):
                    pass

        # Check Boolean
        if pd.api.types.is_bool_dtype(df[col]) or (df[col].nunique() == 2 and set(df[col].dropna().unique()).issubset({0, 1, '0', '1', True, False, 'True', 'False', 'yes', 'no', 'Yes', 'No'})):
            column_types[col] = "Boolean"
            continue

        # Check Numeric (Float/Int)
        if pd.api.types.is_numeric_dtype(df[col]):
            # If numeric but low unique counts, it could be categorical (e.g. Rating, Category ID, Year)
            unique_count = df[col].nunique()
            if unique_count <= 10 and total_rows > 50:
                column_types[col] = "Categorical"
            else:
                column_types[col] = "Numeric"
            continue

        # Categorical vs Text/ID
        unique_count = df[col].nunique()
        # If cardinality is low, or it is a categorical dtype, categorize as Categorical
        if unique_count / total_rows < 0.15 or unique_count <= 30:
            column_types[col] = "Categorical"
        else:
            column_types[col] = "Text/ID"

    return column_types

def generate_summary_statistics(df, column_types):
    """Generates detailed summary statistics for each column type."""
    stats = {}
    
    for col, col_type in column_types.items():
        col_data = df[col]
        missing_count = int(col_data.isnull().sum())
        missing_pct = float(missing_count / len(df)) * 100
        
        col_stats = {
            "type": col_type,
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_count": int(col_data.nunique())
        }
        
        if col_type == "Numeric":
            col_stats.update({
                "mean": float(col_data.mean()) if not col_data.dropna().empty else None,
                "median": float(col_data.median()) if not col_data.dropna().empty else None,
                "std": float(col_data.std()) if not col_data.dropna().empty else None,
                "min": float(col_data.min()) if not col_data.dropna().empty else None,
                "max": float(col_data.max()) if not col_data.dropna().empty else None,
            })
            
            # Outliers detection
            if col_data.nunique() > 1:
                q1 = col_data.quantile(0.25)
                q3 = col_data.quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                outliers = col_data[(col_data < lower_bound) | (col_data > upper_bound)]
                col_stats["outliers_count"] = int(len(outliers))
                col_stats["outliers_pct"] = float(len(outliers) / len(df)) * 100
            else:
                col_stats["outliers_count"] = 0
                col_stats["outliers_pct"] = 0.0
                
        elif col_type == "Categorical":
            value_counts = col_data.value_counts(normalize=True).head(5)
            distribution = {str(k): float(v) * 100 for k, v in value_counts.items()}
            
            top_val = col_data.mode().iloc[0] if not col_data.dropna().empty else None
            top_freq = int(col_data.value_counts().iloc[0]) if not col_data.dropna().empty else 0
            
            col_stats.update({
                "top_value": str(top_val),
                "top_frequency": top_freq,
                "top_pct": float(top_freq / len(df)) * 100 if len(df) > 0 else 0,
                "distribution": distribution
            })
            
        elif col_type == "Datetime":
            non_null_dates = col_data.dropna()
            col_stats.update({
                "min_date": str(non_null_dates.min().strftime('%Y-%m-%d %H:%M:%S')) if not non_null_dates.empty else None,
                "max_date": str(non_null_dates.max().strftime('%Y-%m-%d %H:%M:%S')) if not non_null_dates.empty else None,
                "range_days": int((non_null_dates.max() - non_null_dates.min()).days) if not non_null_dates.empty else 0
            })
            
        stats[col] = col_stats
        
    return stats

def detect_anomalies_iqr(df, column_types):
    """
    Returns index records and descriptions for anomalies detected in all numeric columns.
    Uses Interquartile Range (IQR).
    """
    anomalies = []
    numeric_cols = [c for c, t in column_types.items() if t == "Numeric"]
    
    for col in numeric_cols:
        col_data = df[col].dropna()
        if col_data.nunique() <= 1:
            continue
            
        q1 = col_data.quantile(0.25)
        q3 = col_data.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        col_anomalies = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        
        for idx, row in col_anomalies.head(10).iterrows():
            val = row[col]
            bound_desc = f"below lower bound ({lower_bound:.2f})" if val < lower_bound else f"above upper bound ({upper_bound:.2f})"
            anomalies.append({
                "Index": idx,
                "Column": col,
                "Value": float(val),
                "Reason": f"Value {val} is {bound_desc} (IQR details: Q1={q1:.2f}, Q3={q3:.2f})",
                "Details": row.to_dict()
            })
            
    return anomalies

def identify_missing_and_duplicates(df):
    """Counts overall duplicate rows and lists missing value statistics."""
    duplicate_count = int(df.duplicated().sum())
    missing_stats = df.isnull().sum()
    missing_pct = (df.isnull().sum() / len(df)) * 100
    
    missing_report = {
        col: {"count": int(count), "pct": float(missing_pct[col])}
        for col, count in missing_stats.items() if count > 0
    }
    
    return {
        "duplicate_rows": duplicate_count,
        "missing_values": missing_report
    }

def detect_correlations(df, column_types):
    """Computes correlation coefficients between numeric columns."""
    numeric_cols = [c for c, t in column_types.items() if t == "Numeric"]
    if len(numeric_cols) < 2:
        return []
        
    corr_matrix = df[numeric_cols].corr()
    correlations = []
    
    # Extract upper triangle pairs to avoid duplicates
    cols = corr_matrix.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            col1, col2 = cols[i], cols[j]
            val = corr_matrix.iloc[i, j]
            if not np.isnan(val):
                correlations.append({
                    "column_1": col1,
                    "column_2": col2,
                    "coefficient": float(val),
                    "strength": "Strong" if abs(val) >= 0.7 else "Moderate" if abs(val) >= 0.4 else "Weak",
                    "direction": "Positive" if val > 0 else "Negative"
                })
                
    # Sort by absolute correlation strength
    correlations = sorted(correlations, key=lambda x: abs(x["coefficient"]), reverse=True)
    return correlations
