import pandas as pd
import numpy as np
import os

def create_mock_dataset():
    """Generates a high-quality mock sales dataset and saves it to CSV and Excel."""
    print("Generating mock sales transactions...")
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
            "Date": date.strftime('%Y-%m-%d'),
            "Category": category,
            "Product": product,
            "Region": region,
            "Quantity": quantity,
            "Sales": round(sales, 2),
            "Profit": round(profit, 2)
        })
        
    df = pd.DataFrame(data)
    
    csv_path = "mock_sales_transactions.csv"
    xlsx_path = "mock_sales_transactions.xlsx"
    
    df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path} ({len(df)} rows)")
    
    df.to_excel(xlsx_path, index=False, sheet_name="Sales Log")
    print(f"Saved: {xlsx_path} ({len(df)} rows)")
    
    print("Mock data generation completed successfully!")

if __name__ == "__main__":
    create_mock_dataset()
