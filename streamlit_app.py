
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Automobile Sales Analysis",
    page_icon="🚗",
    layout="wide"
)

sns.set_theme(style="whitegrid")

st.title("🚗 Automobile Sales and Price Analysis")
st.markdown("""
### Complete Exploratory Data Analysis Dashboard
Analyze automobile prices, brands, mileage, fuel types,
transmission, ownership and vehicle characteristics.
""")

st.divider()

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

DATA_PATH = os.path.join(
    os.path.dirname(__file__),
    "automobile_cleaned (1).csv"
)

if not os.path.exists(DATA_PATH):
    st.error("automobile_cleaned (1).csv not found!")
    st.stop()

df = pd.read_csv(DATA_PATH)

# Normalize column names
df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

# Standardize common spelling variations
aliases = {
    "milage": "mileage",
    "mileage_kmpl": "mileage",
    "price": "selling_price",
    "brand": "name",
    "kms_driven": "km_driven",
    "kilometers_driven": "km_driven"
}

df = df.rename(columns={
    old: new for old, new in aliases.items()
    if old in df.columns and new not in df.columns
})

# Convert numeric columns
numeric_columns = [
    "selling_price", "year", "km_driven",
    "mileage", "engine", "max_power", "seats"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.extract(
                r"([-+]?\d*\.?\d+)"
            )[0],
            errors="coerce"
        )

# --------------------------------------------------
# 3. SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.title("🔎 Dashboard Filters")

filtered_df = df.copy()

if "fuel" in df.columns:
    fuel_options = sorted(
        df["fuel"].dropna().astype(str).unique()
    )

    selected_fuel = st.sidebar.multiselect(
        "Select Fuel Type",
        fuel_options,
        default=fuel_options
    )

    filtered_df = filtered_df[
        filtered_df["fuel"].astype(str).isin(selected_fuel)
    ]

if "transmission" in df.columns:
    transmission_options = sorted(
        df["transmission"].dropna().astype(str).unique()
    )

    selected_transmission = st.sidebar.multiselect(
        "Select Transmission",
        transmission_options,
        default=transmission_options
    )

    filtered_df = filtered_df[
        filtered_df["transmission"].astype(str).isin(
            selected_transmission
        )
    ]

if "year" in df.columns and df["year"].notna().any():
    min_year = int(df["year"].min())
    max_year = int(df["year"].max())

    if min_year < max_year:
        year_range = st.sidebar.slider(
            "Manufacturing Year",
            min_year,
            max_year,
            (min_year, max_year)
        )

        filtered_df = filtered_df[
            filtered_df["year"].between(
                year_range[0], year_range[1]
            )
        ]

st.sidebar.metric("Filtered Vehicles", len(filtered_df))

# --------------------------------------------------
# 4. HELPER FUNCTIONS
# --------------------------------------------------

def show_chart(fig, data, description):
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("**📌 Analysis:**")
    st.write(description)

    st.markdown("**📊 Supporting Data Table:**")
    st.dataframe(data, use_container_width=True)


def price_format(value):
    return f"₹{value:,.0f}"


if filtered_df.empty:
    st.warning("No vehicles match the selected filters.")
    st.stop()

if "selling_price" not in filtered_df.columns:
    st.error("The selling_price column is missing.")
    st.stop()

# --------------------------------------------------
# 5. DASHBOARD KPI CARDS
# --------------------------------------------------

st.header("📊 Overall Business Summary")

total_vehicles = len(filtered_df)
average_price = filtered_df["selling_price"].mean()
maximum_price = filtered_df["selling_price"].max()
minimum_price = filtered_df["selling_price"].min()

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Vehicles", f"{total_vehicles:,}")
c2.metric("Average Price", price_format(average_price))
c3.metric("Highest Price", price_format(maximum_price))
c4.metric("Lowest Price", price_format(minimum_price))

st.divider()

# --------------------------------------------------
# GRAPH 1: PRICE DISTRIBUTION
# --------------------------------------------------

st.header("1. Automobile Selling Price Distribution")

fig, ax = plt.subplots(figsize=(10, 5))

prices = filtered_df["selling_price"].dropna()

sns.histplot(
    prices,
    bins=30,
    kde=True,
    ax=ax
)

ax.set_title("Distribution of Automobile Selling Prices")
ax.set_xlabel("Selling Price (₹)")
ax.set_ylabel("Number of Vehicles")

price_table = prices.describe().reset_index()
price_table.columns = ["Statistic", "Value"]

show_chart(
    fig,
    price_table,
    f"The average selling price is {price_format(prices.mean())}. "
    f"The median selling price is {price_format(prices.median())}. "
    "This graph shows the distribution and concentration of vehicle prices."
)

# --------------------------------------------------
# GRAPH 2: AVERAGE PRICE BY BRAND
# --------------------------------------------------

if "name" in filtered_df.columns:

    st.header("2. Average Selling Price by Car Brand")

    brand_df = filtered_df.dropna(
        subset=["name", "selling_price"]
    ).copy()

    brand_df["brand"] = (
        brand_df["name"].astype(str).str.split().str[0]
    )

    brand_table = (
        brand_df.groupby("brand")
        .agg(
            Average_Price=("selling_price", "mean"),
            Total_Vehicles=("selling_price", "count"),
            Maximum_Price=("selling_price", "max")
        )
        .sort_values("Average_Price", ascending=False)
        .head(15)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.barplot(
        data=brand_table,
        x="Average_Price",
        y="brand",
        ax=ax
    )

    ax.set_title("Top 15 Brands by Average Selling Price")
    ax.set_xlabel("Average Price (₹)")
    ax.set_ylabel("Car Brand")

    show_chart(
        fig,
        brand_table,
        "This graph compares average selling prices across brands. "
        "It helps identify premium and budget automobile brands."
    )

# --------------------------------------------------
# GRAPH 3: FUEL TYPE DISTRIBUTION
# --------------------------------------------------

if "fuel" in filtered_df.columns:

    st.header("3. Distribution of Vehicles by Fuel Type")

    fuel_table = (
        filtered_df["fuel"]
        .value_counts()
        .rename_axis("Fuel Type")
        .reset_index(name="Vehicle Count")
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.pie(
        fuel_table["Vehicle Count"],
        labels=fuel_table["Fuel Type"],
        autopct="%1.1f%%",
        startangle=90
    )

    ax.set_title("Automobile Fuel Type Distribution")

    show_chart(
        fig,
        fuel_table,
        "This chart shows the percentage share of petrol, diesel, "
        "CNG and other fuel categories in the dataset."
    )

# --------------------------------------------------
# GRAPH 4: PRICE BY FUEL TYPE
# --------------------------------------------------

if "fuel" in filtered_df.columns:

    st.header("4. Average Selling Price by Fuel Type")

    fuel_price = (
        filtered_df.groupby("fuel")
        .agg(
            Average_Price=("selling_price", "mean"),
            Total_Vehicles=("selling_price", "count"),
            Median_Price=("selling_price", "median")
        )
        .sort_values("Average_Price", ascending=False)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.barplot(
        data=fuel_price,
        x="fuel",
        y="Average_Price",
        ax=ax
    )

    ax.set_title("Average Selling Price by Fuel Type")
    ax.set_xlabel("Fuel Type")
    ax.set_ylabel("Average Price (₹)")

    show_chart(
        fig,
        fuel_price,
        "This comparison identifies how average vehicle prices "
        "vary across different fuel categories."
    )


# --------------------------------------------------
# GRAPH 5: PRICE BY TRANSMISSION (CORRECTED)
# --------------------------------------------------

if "transmission" in filtered_df.columns:

    st.header("5. Transmission Type vs Average Selling Price")

    # Step 1: Clean transmission values
    transmission_df = filtered_df.copy()

    transmission_df["transmission"] = (
        transmission_df["transmission"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Step 2: Standardize categories
    def clean_transmission(value):

        if "manual" in value:
            return "Manual"

        elif "automatic" in value:
            return "Automatic"

        else:
            return None

    transmission_df["transmission"] = (
        transmission_df["transmission"]
        .apply(clean_transmission)
    )

    # Step 3: Remove invalid and missing values
    transmission_df = transmission_df.dropna(
        subset=["transmission", "selling_price"]
    )

    if transmission_df.empty:

        st.warning(
            "No valid Manual or Automatic transmission records found."
        )

    else:

        # Step 4: Calculate statistics
        transmission_table = (
            transmission_df.groupby("transmission")
            .agg(
                Total_Vehicles=("selling_price", "count"),
                Average_Price=("selling_price", "mean"),
                Median_Price=("selling_price", "median"),
                Minimum_Price=("selling_price", "min"),
                Maximum_Price=("selling_price", "max"),
                Standard_Deviation=("selling_price", "std")
            )
            .reset_index()
        )

        # Step 5: Arrange categories
        order = ["Manual", "Automatic"]

        transmission_table["transmission"] = pd.Categorical(
            transmission_table["transmission"],
            categories=order,
            ordered=True
        )

        transmission_table = (
            transmission_table
            .sort_values("transmission")
        )

        # Step 6: Draw corrected bar chart
        fig, ax = plt.subplots(figsize=(9, 5))

        bars = ax.bar(
            transmission_table["transmission"].astype(str),
            transmission_table["Average_Price"],
            width=0.5,
            edgecolor="black"
        )

        # Add price labels above bars
        for bar in bars:
            height = bar.get_height()

            ax.annotate(
                f"₹{height:,.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=10,
                fontweight="bold"
            )

        ax.set_title(
            "Average Selling Price: Manual vs Automatic",
            fontsize=14,
            fontweight="bold"
        )

        ax.set_xlabel("Transmission Type")
        ax.set_ylabel("Average Selling Price (₹)")

        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        # Step 7: Display detailed analysis table
        st.subheader("Transmission Price Comparison Table")

        display_table = transmission_table.copy()

        price_columns = [
            "Average_Price",
            "Median_Price",
            "Minimum_Price",
            "Maximum_Price",
            "Standard_Deviation"
        ]

        for col in price_columns:
            display_table[col] = display_table[col].round(2)

        st.dataframe(
            display_table,
            use_container_width=True,
            hide_index=True
        )

        # Step 8: Display interpretation
        st.subheader("📌 Graph Analysis")

        if len(transmission_table) == 2:

            manual_price = transmission_table.loc[
                transmission_table["transmission"] == "Manual",
                "Average_Price"
            ].iloc[0]

            automatic_price = transmission_table.loc[
                transmission_table["transmission"] == "Automatic",
                "Average_Price"
            ].iloc[0]

            difference = abs(manual_price - automatic_price)

            if manual_price > automatic_price:
                result = "Manual vehicles"
            elif automatic_price > manual_price:
                result = "Automatic vehicles"
            else:
                result = "Both transmission categories"

            st.write(
                f"""
                - Average Manual Price: ₹{manual_price:,.2f}
                - Average Automatic Price: ₹{automatic_price:,.2f}
                - Absolute Price Difference: ₹{difference:,.2f}
                - Higher Average Price: {result}

                This analysis compares the average resale prices
                of manual and automatic transmission vehicles.
                """
            )

        else:
            st.info(
                "Only one valid transmission category is available "
                "in the selected dataset."
            )

        st.caption(
            "Invalid transmission categories and missing values "
            "are excluded from this comparison."
        )

# --------------------------------------------------
# GRAPH 6: MANUFACTURING YEAR VS PRICE
# --------------------------------------------------

if "year" in filtered_df.columns:

    st.header("6. Manufacturing Year vs Selling Price")

    year_table = (
        filtered_df.groupby("year")
        .agg(
            Average_Price=("selling_price", "mean"),
            Vehicle_Count=("selling_price", "count")
        )
        .reset_index()
        .sort_values("year")
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.lineplot(
        data=year_table,
        x="year",
        y="Average_Price",
        marker="o",
        ax=ax
    )

    ax.set_title("Manufacturing Year vs Average Selling Price")
    ax.set_xlabel("Manufacturing Year")
    ax.set_ylabel("Average Price (₹)")

    show_chart(
        fig,
        year_table,
        "This trend shows how average resale prices vary "
        "with the manufacturing year of vehicles."
    )

# --------------------------------------------------
# GRAPH 7: MILEAGE VS PRICE
# --------------------------------------------------

# --------------------------------------------------
# GRAPH 7: MILEAGE VS SELLING PRICE
# --------------------------------------------------

st.header("7. Mileage vs Selling Price")

# Make a copy of the filtered dataset
mileage_df = filtered_df.copy()

# Check mileage column
if "mileage" not in mileage_df.columns:

    st.error("Mileage column is missing from dataset.")

else:

    # Convert mileage to numeric
    mileage_df["mileage"] = pd.to_numeric(
        mileage_df["mileage"]
        .astype(str)
        .str.extract(r"([-+]?\d*\.?\d+)")[0],
        errors="coerce"
    )

    # Convert selling price to numeric
    mileage_df["selling_price"] = pd.to_numeric(
        mileage_df["selling_price"],
        errors="coerce"
    )

    # Remove infinite values
    mileage_df = mileage_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Count valid and missing values
    total_records = len(mileage_df)

    missing_mileage = mileage_df["mileage"].isna().sum()

    valid_mileage = mileage_df["mileage"].notna().sum()

    # Display metrics
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", total_records)
    col2.metric("Valid Mileage", valid_mileage)
    col3.metric("Missing Mileage", missing_mileage)

    # Diagnostic table
    st.subheader("Mileage Data Information")

    st.write(
        "Mileage values are checked and converted into numeric format."
    )

    st.dataframe(
        mileage_df[
            ["mileage", "selling_price"]
        ].head(20),
        use_container_width=True
    )

    # Keep only valid records for plotting
    valid_df = mileage_df.dropna(
        subset=["mileage", "selling_price"]
    ).copy()

    valid_df = valid_df[
        (valid_df["mileage"] > 0) &
        (valid_df["selling_price"] > 0)
    ]

    if len(valid_df) > 0:

        # Create scatter plot
        fig, ax = plt.subplots(figsize=(11, 6))

        sns.scatterplot(
            data=valid_df,
            x="mileage",
            y="selling_price",
            alpha=0.6,
            s=50,
            ax=ax
        )

        ax.set_title(
            "Mileage vs Selling Price",
            fontsize=15,
            fontweight="bold"
        )

        ax.set_xlabel("Mileage")
        ax.set_ylabel("Selling Price (₹)")
        ax.grid(alpha=0.3)

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        # Statistical information
        st.subheader("Mileage Statistical Analysis")

        st.dataframe(
            valid_df[
                ["mileage", "selling_price"]
            ].describe().round(2),
            use_container_width=True
        )

        # Correlation
        correlation = valid_df[
            ["mileage", "selling_price"]
        ].corr().iloc[0, 1]

        st.metric(
            "Mileage vs Selling Price Correlation",
            f"{correlation:.3f}"
        )

        # Supporting data
        st.subheader("Supporting Data Table")

        st.dataframe(
            valid_df[
                ["name", "model_year", "mileage", "selling_price"]
            ].head(100),
            use_container_width=True,
            hide_index=True
        )

        st.success(
            f"Graph generated using {len(valid_df)} valid records."
        )

    else:

        st.warning(
            "No valid mileage records are available. "
            "The original mileage data must be recovered "
            "before this graph can be generated."
        )

        st.info(
            "No artificial mileage values have been added. "
            "This protects the accuracy of your analysis."
        )

# --------------------------------------------------
# GRAPH 8: KILOMETERS DRIVEN VS PRICE
# --------------------------------------------------

if "km_driven" in filtered_df.columns:

    st.header("8. Kilometers Driven vs Selling Price")

    km_df = filtered_df.dropna(
        subset=["km_driven", "selling_price"]
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.scatterplot(
        data=km_df,
        x="km_driven",
        y="selling_price",
        alpha=0.6,
        ax=ax
    )

    ax.set_title("Kilometers Driven vs Selling Price")
    ax.set_xlabel("Kilometers Driven")
    ax.set_ylabel("Selling Price (₹)")

    show_chart(
        fig,
        km_df[
            ["km_driven", "selling_price"]
        ].head(100),
        "This graph examines whether vehicles with higher "
        "kilometer readings tend to have lower resale prices."
    )

# --------------------------------------------------
# GRAPH 9: ENGINE CAPACITY VS PRICE
# --------------------------------------------------

if "engine" in filtered_df.columns:

    st.header("9. Engine Capacity vs Selling Price")

    engine_df = filtered_df.dropna(
        subset=["engine", "selling_price"]
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.scatterplot(
        data=engine_df,
        x="engine",
        y="selling_price",
        alpha=0.6,
        ax=ax
    )

    ax.set_title("Engine Capacity vs Selling Price")
    ax.set_xlabel("Engine Capacity (CC)")
    ax.set_ylabel("Selling Price (₹)")

    show_chart(
        fig,
        engine_df[
            ["engine", "selling_price"]
        ].head(100),
        "This analysis explores whether vehicles with larger "
        "engine capacities have higher selling prices."
    )

# --------------------------------------------------
# GRAPH 10: OWNER TYPE VS PRICE
# --------------------------------------------------

if "owner" in filtered_df.columns:

    st.header("10. Previous Owner Type vs Selling Price")

    owner_table = (
        filtered_df.groupby("owner")
        .agg(
            Average_Price=("selling_price", "mean"),
            Vehicle_Count=("selling_price", "count"),
            Median_Price=("selling_price", "median")
        )
        .reset_index()
        .sort_values("Average_Price", ascending=False)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=owner_table,
        x="Average_Price",
        y="owner",
        ax=ax
    )

    ax.set_title("Average Selling Price by Previous Owner")
    ax.set_xlabel("Average Price (₹)")
    ax.set_ylabel("Owner Type")

    show_chart(
        fig,
        owner_table,
        "This graph compares vehicle prices based on the "
        "number or category of previous owners."
    )

# --------------------------------------------------
# 11. COMPLETE DATASET TABLE
# --------------------------------------------------

st.divider()

st.header("📋 Complete Automobile Dataset")

st.write(
    "Explore the cleaned automobile dataset after applying "
    "the selected dashboard filters."
)

st.dataframe(
    filtered_df,
    use_container_width=True,
    height=450
)

st.download_button(
    label="⬇️ Download Filtered Dataset",
    data=filtered_df.to_csv(index=False).encode("utf-8"),
    file_name="automobile_filtered_data.csv",
    mime="text/csv"
)

# --------------------------------------------------
# 12. CORRELATION ANALYSIS
# --------------------------------------------------

st.divider()

st.header("📈 Numerical Correlation Analysis")

numeric_data = filtered_df.select_dtypes(
    include=np.number
)

if numeric_data.shape[1] >= 2:

    correlation = numeric_data.corr()

    fig, ax = plt.subplots(figsize=(11, 7))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    ax.set_title("Automobile Feature Correlation Matrix")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Correlation Values")
    st.dataframe(correlation, use_container_width=True)

# --------------------------------------------------
# 13. FINAL SUMMARY
# --------------------------------------------------

st.divider()

st.header("📝 Project Summary")

st.write(f"""
- Total vehicles analyzed: **{total_vehicles:,}**
- Average selling price: **{price_format(average_price)}**
- Highest selling price: **{price_format(maximum_price)}**
- Lowest selling price: **{price_format(minimum_price)}**
- Numerical features analyzed: **{numeric_data.shape[1]}**

The dashboard provides insights into vehicle pricing,
brand performance, fuel preferences, transmission,
mileage, engine capacity and ownership.
""")

st.success("Automobile Sales Analysis Dashboard Loaded Successfully!")

st.caption("Automobile Sales and Price Analysis | Data Analytics Project")
