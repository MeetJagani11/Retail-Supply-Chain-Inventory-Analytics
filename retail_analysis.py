import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("retail_supply_chain_cleaned.csv")

# Task 1: Basic Dataset Inspection
print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- FIRST 5 ROWS ---")
print(df.head())

print("\n--- DATA TYPES ---")
print(df.dtypes)

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DUPLICATE ROWS ---")
print(df.duplicated().sum())

print("\n--- UNIQUE ORDER IDs ---")
print(df["order_id"].nunique())

print("\n--- NUMERICAL SUMMARY ---")
print(df.describe())

print("\n--- ORDER STATUS COUNTS ---")
print(df["order_status"].value_counts())

print("\n--- PRODUCT CATEGORY COUNTS ---")
print(df["product_category"].value_counts())

###############################################################################

# TASK 2: SALES PERFORMANCE ANALYSIS

# Total Revenue
total_revenue = df["revenue"].sum()

# Total Cost
total_cost = df["estimated_cost"].sum()

# Total Profit
total_profit = df["gross_profit"].sum()

# Total Orders
total_orders = df["order_id"].nunique()

# Total Quantity Sold
total_quantity = df["order_quantity"].sum()

# Profit Margin
profit_margin = (total_profit / total_revenue) * 100

print("\n--- SALES PERFORMANCE ---")
print("Total Orders:", total_orders)
print("Total Quantity Sold:", total_quantity)
print("Total Revenue:", round(total_revenue, 2))
print("Total Cost:", round(total_cost, 2))
print("Total Profit:", round(total_profit, 2))
print("Profit Margin:", round(profit_margin, 2), "%")

# Monthly Revenue Analysis
df["order_date"] = pd.to_datetime(df["order_date"])

df["month"] = df["order_date"].dt.to_period("M")

monthly_sales = df.groupby("month").agg(
    total_revenue=("revenue", "sum"),
    total_profit=("gross_profit", "sum"),
    total_orders=("order_id", "nunique")
).reset_index()

print("\n--- MONTHLY SALES ---")
print(monthly_sales.head(12))

# Save Analysis
monthly_sales.to_csv("monthly_sales_analysis.csv", index=False)

####################################################################################

# TASK 3: CATEGORY-WISE ANALYSIS

category_analysis = df.groupby("product_category").agg(
    total_orders=("order_id", "nunique"),
    total_quantity=("order_quantity", "sum"),
    total_revenue=("revenue", "sum"),
    total_cost=("estimated_cost", "sum"),
    total_profit=("gross_profit", "sum")
).reset_index()

category_analysis["profit_margin"] = (
    category_analysis["total_profit"] /
    category_analysis["total_revenue"] * 100
).round(2)

category_analysis = category_analysis.sort_values(
    by="total_revenue", ascending=False
)

print("\n--- CATEGORY PERFORMANCE ---")
print(category_analysis.to_string(index=False))

# Highest Revenue Category
print("\nHighest Revenue Category:")
print(category_analysis.loc[
    category_analysis["total_revenue"].idxmax(), "product_category"
])

# Highest Profit Category
print("\nHighest Profit Category:")
print(category_analysis.loc[
    category_analysis["total_profit"].idxmax(), "product_category"
])

# Save Result
category_analysis.to_csv(
    "category_performance_analysis.csv", index=False
)

# Revenue Chart
plt.figure(figsize=(10, 5))
sns.barplot(
    data=category_analysis,
    x="product_category",
    y="total_revenue"
)
plt.title("Revenue by Product Category")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig("category_revenue.png")
plt.show()

# Profit Chart
plt.figure(figsize=(10, 5))
sns.barplot(
    data=category_analysis,
    x="product_category",
    y="total_profit"
)
plt.title("Profit by Product Category")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig("category_profit.png")
plt.show()

################################################################################

# TASK 4: WAREHOUSE PERFORMANCE

warehouse_analysis = df.groupby("warehouse").agg(
    total_orders=("order_id", "nunique"),
    total_quantity=("order_quantity", "sum"),
    total_revenue=("revenue", "sum"),
    total_profit=("gross_profit", "sum"),
    avg_delivery_days=("actual_delivery_days", "mean")
).reset_index()

warehouse_analysis["profit_margin"] = (
    warehouse_analysis["total_profit"] /
    warehouse_analysis["total_revenue"] * 100
).round(2)

warehouse_analysis["avg_delivery_days"] = (
    warehouse_analysis["avg_delivery_days"].round(2)
)

warehouse_analysis = warehouse_analysis.sort_values(
    by="total_revenue", ascending=False
)

print("\n--- WAREHOUSE PERFORMANCE ---")
print(warehouse_analysis.to_string(index=False))

print("\nHighest Revenue Warehouse:")
print(warehouse_analysis.loc[
    warehouse_analysis["total_revenue"].idxmax(), "warehouse"
])

print("\nHighest Profit Warehouse:")
print(warehouse_analysis.loc[
    warehouse_analysis["total_profit"].idxmax(), "warehouse"
])

warehouse_analysis.to_csv(
    "warehouse_performance_analysis.csv", index=False
)

# Revenue Chart
plt.figure(figsize=(10, 5))
sns.barplot(
    data=warehouse_analysis,
    x="warehouse",
    y="total_revenue"
)
plt.title("Revenue by Warehouse")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("warehouse_revenue.png")
plt.show()

# Profit Chart
plt.figure(figsize=(10, 5))
sns.barplot(
    data=warehouse_analysis,
    x="warehouse",
    y="total_profit"
)
plt.title("Profit by Warehouse")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("warehouse_profit.png")
plt.show()

##########################################################################################

# TASK 5: SUPPLIER PERFORMANCE

supplier_analysis = df.groupby("supplier").agg(
    total_orders=("order_id", "nunique"),
    total_quantity=("order_quantity", "sum"),
    total_revenue=("revenue", "sum"),
    total_cost=("estimated_cost", "sum"),
    total_profit=("gross_profit", "sum"),
    avg_lead_time=("supplier_lead_time_days", "mean")
).reset_index()

supplier_analysis["profit_margin"] = (
    supplier_analysis["total_profit"] /
    supplier_analysis["total_revenue"] * 100
).round(2)

supplier_analysis["avg_lead_time"] = (
    supplier_analysis["avg_lead_time"].round(2)
)

supplier_analysis = supplier_analysis.sort_values(
    by="total_revenue", ascending=False
)

print("\n--- SUPPLIER PERFORMANCE ---")
print(supplier_analysis.to_string(index=False))

print("\nHighest Revenue Supplier:")
print(supplier_analysis.loc[
    supplier_analysis["total_revenue"].idxmax(), "supplier"
])

print("\nHighest Profit Supplier:")
print(supplier_analysis.loc[
    supplier_analysis["total_profit"].idxmax(), "supplier"
])

print("\nFastest Supplier (Lowest Lead Time):")
print(supplier_analysis.loc[
    supplier_analysis["avg_lead_time"].idxmin(), "supplier"
])

supplier_analysis.to_csv(
    "supplier_performance_analysis.csv", index=False
)

# Revenue Chart
plt.figure(figsize=(10, 5))
sns.barplot(
    data=supplier_analysis,
    x="supplier",
    y="total_revenue"
)
plt.title("Revenue by Supplier")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("supplier_revenue.png")
plt.show()

# Lead Time Chart
plt.figure(figsize=(10, 5))
sns.barplot(
    data=supplier_analysis,
    x="supplier",
    y="avg_lead_time"
)
plt.title("Average Supplier Lead Time")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("supplier_lead_time.png")
plt.show()

############################################################################################

# TASK 6: DELIVERY DELAY ANALYSIS

delivery_analysis = df.groupby("order_status").agg(
    total_orders=("order_id", "nunique"),
    avg_delivery_days=("actual_delivery_days", "mean"),
    avg_lead_time=("supplier_lead_time_days", "mean"),
    total_revenue=("revenue", "sum")
).reset_index()

delivery_analysis["avg_delivery_days"] = (
    delivery_analysis["avg_delivery_days"].round(2)
)

delivery_analysis["avg_lead_time"] = (
    delivery_analysis["avg_lead_time"].round(2)
)

print("\n--- DELIVERY PERFORMANCE ---")
print(delivery_analysis.to_string(index=False))

# Delivered vs Delayed
completed = df[df["order_status"].isin(["Delivered", "Delayed"])].copy()

delayed_orders = len(completed[completed["order_status"] == "Delayed"])
completed_orders = len(completed)

delay_rate = delayed_orders / completed_orders * 100

print("\nDelayed Orders:", delayed_orders)
print("Completed Delivered/Delayed Orders:", completed_orders)
print("Delay Rate:", round(delay_rate, 2), "%")

# Average delivery time for completed orders
print(
    "Average Actual Delivery Days:",
    round(completed["actual_delivery_days"].mean(), 2)
)

delivery_analysis.to_csv(
    "delivery_performance_analysis.csv", index=False
)

# Status Count Chart
plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="order_status")
plt.title("Order Status Distribution")
plt.xlabel("Order Status")
plt.ylabel("Number of Orders")
plt.tight_layout()
plt.savefig("order_status_distribution.png")
plt.show()

# Average Delivery Time Chart
plt.figure(figsize=(9, 5))
sns.barplot(
    data=delivery_analysis,
    x="order_status",
    y="avg_delivery_days"
)
plt.title("Average Delivery Days by Order Status")
plt.tight_layout()
plt.savefig("average_delivery_by_status.png")
plt.show()

############################################################################################

# TASK 7: INVENTORY & REORDER ANALYSIS

# Create Stock Status
df["stock_status"] = np.where(
    df["inventory_stock"] <= df["reorder_level"],
    "Reorder Required",
    "Stock Available"
)

# Overall Inventory Summary
total_products = len(df)
reorder_count = (df["stock_status"] == "Reorder Required").sum()
available_count = (df["stock_status"] == "Stock Available").sum()

print("\n--- INVENTORY SUMMARY ---")
print("Total Orders:", total_products)
print("Reorder Required:", reorder_count)
print("Stock Available:", available_count)
print("Reorder Percentage:",
      round(reorder_count / total_products * 100, 2), "%")

# Warehouse-wise Inventory
warehouse_inventory = df.groupby("warehouse").agg(
    total_orders=("order_id", "nunique"),
    total_stock=("inventory_stock", "sum"),
    avg_stock=("inventory_stock", "mean"),
    avg_reorder_level=("reorder_level", "mean"),
    reorder_required=("stock_status",
                      lambda x: (x == "Reorder Required").sum())
).reset_index()

warehouse_inventory["reorder_percentage"] = (
    warehouse_inventory["reorder_required"] /
    warehouse_inventory["total_orders"] * 100
).round(2)

print("\n--- WAREHOUSE INVENTORY ---")
print(warehouse_inventory.to_string(index=False))

# Category-wise Inventory
category_inventory = df.groupby("product_category").agg(
    total_orders=("order_id", "nunique"),
    total_stock=("inventory_stock", "sum"),
    reorder_required=("stock_status",
                      lambda x: (x == "Reorder Required").sum())
).reset_index()

category_inventory["reorder_percentage"] = (
    category_inventory["reorder_required"] /
    category_inventory["total_orders"] * 100
).round(2)

print("\n--- CATEGORY INVENTORY ---")
print(category_inventory.to_string(index=False))

# Save Results
warehouse_inventory.to_csv(
    "warehouse_inventory_analysis.csv", index=False
)

category_inventory.to_csv(
    "category_inventory_analysis.csv", index=False
)

# Reorder Status Chart
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="stock_status")
plt.title("Inventory Reorder Status")
plt.tight_layout()
plt.savefig("inventory_reorder_status.png")
plt.show()

# Category Reorder Chart
plt.figure(figsize=(10, 5))
sns.barplot(
    data=category_inventory,
    x="product_category",
    y="reorder_required"
)
plt.title("Reorder Required by Category")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig("category_reorder_analysis.png")
plt.show()

#############################################################################################

# TASK 8: BUSINESS INSIGHTS SUMMARY 

print("\n========== RETAIL SUPPLY CHAIN BUSINESS INSIGHTS ==========")

print("\n1. SALES PERFORMANCE")
print("Total Revenue: ₹", round(df["revenue"].sum(), 2))
print("Total Profit: ₹", round(df["gross_profit"].sum(), 2))

print("\n2. CATEGORY INSIGHTS")
print("Top Revenue Category:",
      df.groupby("product_category")["revenue"].sum().idxmax())

print("Top Profit Category:",
      df.groupby("product_category")["gross_profit"].sum().idxmax())

print("\n3. WAREHOUSE INSIGHTS")
print("Top Revenue Warehouse:",
      df.groupby("warehouse")["revenue"].sum().idxmax())

print("\n4. SUPPLIER INSIGHTS")
print("Top Revenue Supplier:",
      df.groupby("supplier")["revenue"].sum().idxmax())

print("\n5. DELIVERY INSIGHTS")
print("Delayed Orders:",
      (df["order_status"] == "Delayed").sum())

print("\n6. INVENTORY INSIGHTS")
print("Products Requiring Reorder:",
      (df["inventory_stock"] <= df["reorder_level"]).sum())

print("\n==========================================================")
