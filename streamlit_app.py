
import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Automobile Sales Analysis",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

sns.set_theme(style="whitegrid", context="notebook")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CLEANED_FILE = os.path.join(
    BASE_DIR, "automobile_cleaned (1).csv"
)

ORIGINAL_FILE = os.path.join(
    BASE_DIR, "original_automobile.csv"
)

# ==========================================================
# 2. CUSTOM HELPER FUNCTIONS
# ==========================================================

def normalize_columns(data):

    data.columns = [
        str(c).strip().lower().replace(" ", "_")
        for c in data.columns
    ]

    aliases = {
        "milage": "mileage",
        "mileage_kmpl": "mileage",
        "price": "selling_price",
        "brand": "name",
        "year": "model_year",
        "fuel": "fuel_type",
        "engine_cc": "engine_capacity",
        "max_power": "horsepower"
    }

    for old, new in aliases.items():

        if old in data.columns and new not in data.columns:
            data.rename(columns={old: new}, inplace=True)

    return data


def numeric_convert(series):

    return pd.to_numeric(
        series.astype("string")
        .str.replace(",", "", regex=False)
        .str.extract(r"([-+]?\d*\.?\d+)")[0],
        errors="coerce"
    )


def clean_text(series):

    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )


def money(value):

    if pd.isna(value):
        return "N/A"

    return f"₹{value:,.0f}"


def get_brand(name):

    if pd.isna(name):
        return "Unknown"

    return str(name).strip().split()[0]


def show_table(data, title="Supporting Data Table"):

    st.subheader(title)

    if data.empty:
        st.info("No records available.")

    else:
        st.dataframe(
            data,
            use_container_width=True,
            hide_index=True
        )


def show_chart(fig, data, analysis):

    st.pyplot(fig, use_container_width=True)

    plt.close(fig)

    st.markdown("**📌 Graph Analysis**")

    st.write(analysis)

    show_table(data)


def clean_figure():

    return plt.subplots(figsize=(11, 6))


# ==========================================================
# 3. DASHBOARD HEADER
# ==========================================================

st.title("🚗 Automobile Sales and Price Analysis")

st.markdown("""
### Complete Exploratory Data Analysis Dashboard

Analyze automobile prices, brands, mileage, fuel types,
transmission systems, vehicle conditions and specifications.

This dashboard provides interactive visualizations,
statistical summaries and detailed supporting tables.
""")

st.divider()


# ==========================================================
# 4. LOAD CLEANED DATASET
# ==========================================================

if not os.path.exists(CLEANED_FILE):

    st.error(
        "automobile_cleaned (1).csv was not found. "
        "Check your GitHub repository."
    )

    st.stop()


df = pd.read_csv(CLEANED_FILE)

df = normalize_columns(df)

# Convert numerical columns

numeric_columns = [
    "selling_price",
    "model_year",
    "mileage",
    "engine_capacity",
    "horsepower",
    "car_age",
    "km_driven",
    "seats"
]

for col in numeric_columns:

    if col in df.columns:

        df[col] = numeric_convert(df[col])


df = df.replace([np.inf, -np.inf], np.nan)

if "selling_price" not in df.columns:

    st.error("Selling price column is missing.")

    st.stop()


df = df[
    df["selling_price"].notna() &
    (df["selling_price"] > 0)
].copy()


# ==========================================================
# 5. RESTORE ACTUAL MILEAGE VALUES
# ==========================================================

st.header("🔧 Data Recovery and Validation")

if os.path.exists(ORIGINAL_FILE):

    original_df = pd.read_csv(ORIGINAL_FILE)

    original_df = normalize_columns(original_df)

    if "mileage" not in original_df.columns:

        st.warning(
            "Original dataset does not contain mileage."
        )

    else:

        original_df["mileage"] = numeric_convert(
            original_df["mileage"]
        )

        preferred_keys = [
            "name",
            "model",
            "model_year",
            "fuel_type",
            "engine",
            "engine_capacity",
            "horsepower",
            "transmission",
            "ext_col",
            "int_col",
            "accident",
            "clean_title",
            "selling_price"
        ]

        match_keys = [
            col for col in preferred_keys
            if col in df.columns
            and col in original_df.columns
        ]

        if len(match_keys) < 3:

            st.warning(
                "Insufficient matching columns. "
                "Actual mileage recovery was skipped."
            )

        else:

            recovery_source = original_df[
                match_keys + ["mileage"]
            ].copy()

            recovery_source = recovery_source.dropna(
                subset=["mileage"]
            )

            for col in match_keys:

                if col in [
                    "model_year",
                    "selling_price",
                    "engine",
                    "engine_capacity",
                    "horsepower"
                ]:

                    df[col] = numeric_convert(df[col])

                    recovery_source[col] = numeric_convert(
                        recovery_source[col]
                    )

                else:

                    df[col] = clean_text(df[col])

                    recovery_source[col] = clean_text(
                        recovery_source[col]
                    )

            def create_key(data):

                return (
                    data[match_keys]
                    .astype("string")
                    .fillna("__missing__")
                    .agg("||".join, axis=1)
                )

            df["_recovery_key"] = create_key(df)

            recovery_source["_recovery_key"] = create_key(
                recovery_source
            )

            mileage_lookup = (
                recovery_source
                .groupby("_recovery_key")["mileage"]
                .agg(lambda x: x.mode().iloc[0])
            )

            missing_before = int(
                df["mileage"].isna().sum()
            ) if "mileage" in df.columns else len(df)

            if "mileage" not in df.columns:
                df["mileage"] = np.nan

            recovered_values = df["_recovery_key"].map(
                mileage_lookup
            )

            df["mileage"] = df["mileage"].fillna(
                recovered_values
            )

            recovered_count = (
                missing_before -
                int(df["mileage"].isna().sum())
            )

            df.drop(
                columns=["_recovery_key"],
                inplace=True
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Previously Missing",
                missing_before
            )

            c2.metric(
                "Successfully Recovered",
                recovered_count
            )

            c3.metric(
                "Still Missing",
                int(df["mileage"].isna().sum())
            )

            st.success(
                f"Recovered {recovered_count:,} actual mileage values."
            )

else:

    st.warning(
        "original_automobile.csv not found. "
        "Mileage recovery is skipped. "
        "Upload the original dataset to enable recovery."
    )

# Do not overwrite the source CSV on Streamlit Cloud.
# The recovered values remain available in this dashboard session.


# ==========================================================
# 6. SIDEBAR FILTERS
# ==========================================================

st.sidebar.title("🔎 Dashboard Filters")

filtered_df = df.copy()

if "fuel_type" in df.columns:

    fuel_options = sorted(
        df["fuel_type"].dropna().astype(str).unique()
    )

    selected_fuel = st.sidebar.multiselect(
        "Select Fuel Type",
        fuel_options,
        default=fuel_options
    )

    filtered_df = filtered_df[
        filtered_df["fuel_type"].astype(str).isin(
            selected_fuel
        )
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


if "model_year" in df.columns:

    years = df["model_year"].dropna()

    if len(years) > 0:

        min_year = int(years.min())
        max_year = int(years.max())

        if min_year < max_year:

            year_range = st.sidebar.slider(
                "Manufacturing Year",
                min_year,
                max_year,
                (min_year, max_year)
            )

            filtered_df = filtered_df[
                filtered_df["model_year"].between(
                    year_range[0],
                    year_range[1]
                )
            ]


st.sidebar.divider()

st.sidebar.metric("Total Vehicles", len(df))

st.sidebar.metric(
    "Filtered Vehicles",
    len(filtered_df)
)

if filtered_df.empty:

    st.warning("No vehicles match selected filters.")

    st.stop()


# ==========================================================
# 7. BUSINESS SUMMARY / KPI CARDS
# ==========================================================

st.header("📊 Overall Business Summary")

total_vehicles = len(filtered_df)

average_price = filtered_df["selling_price"].mean()

median_price = filtered_df["selling_price"].median()

maximum_price = filtered_df["selling_price"].max()

minimum_price = filtered_df["selling_price"].min()

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Vehicles",
    f"{total_vehicles:,}"
)

c2.metric(
    "Average Price",
    money(average_price)
)

c3.metric(
    "Median Price",
    money(median_price)
)

c4.metric(
    "Highest Price",
    money(maximum_price)
)

st.divider()


# ==========================================================
# GRAPH 1: PRICE DISTRIBUTION
# ==========================================================

st.header("1. Automobile Selling Price Distribution")

prices = filtered_df["selling_price"].dropna()

fig, ax = plt.subplots(figsize=(11, 5))

sns.histplot(
    prices,
    bins=30,
    kde=len(prices) > 1,
    ax=ax
)

ax.set_title(
    "Distribution of Automobile Selling Prices",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel("Selling Price (₹)")
ax.set_ylabel("Number of Vehicles")

plt.tight_layout()

price_table = prices.describe().round(2).rename(
    "Value"
).reset_index()

price_table.columns = ["Statistic", "Value"]

show_chart(
    fig,
    price_table,
    f"Average selling price: {money(prices.mean())}. "
    f"Median selling price: {money(prices.median())}. "
    "The histogram displays the distribution of vehicle prices."
)

st.divider()


# ==========================================================
# GRAPH 2: BRAND VS PRICE
# ==========================================================

st.header("2. Average Selling Price by Brand")

if "name" in filtered_df.columns:

    brand_df = filtered_df.copy()

    brand_df["brand"] = brand_df["name"].apply(get_brand)

    brand_table = (
        brand_df.groupby("brand")
        .agg(
            Average_Price=("selling_price", "mean"),
            Median_Price=("selling_price", "median"),
            Vehicle_Count=("selling_price", "count")
        )
        .sort_values(
            "Average_Price",
            ascending=False
        )
        .head(15)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    sns.barplot(
        data=brand_table,
        x="Average_Price",
        y="brand",
        hue="brand",
        legend=False,
        ax=ax
    )

    ax.set_title("Top 15 Brands by Average Selling Price")
    ax.set_xlabel("Average Selling Price (₹)")
    ax.set_ylabel("Brand")

    plt.tight_layout()

    show_chart(
        fig,
        brand_table.round(2),
        "This graph compares average automobile selling prices "
        "across the top 15 brands."
    )

st.divider()


# ==========================================================
# GRAPH 3: FUEL DISTRIBUTION
# ==========================================================

st.header("3. Vehicle Distribution by Fuel Type")

if "fuel_type" in filtered_df.columns:

    fuel_table = (
        filtered_df["fuel_type"]
        .value_counts()
        .rename_axis("Fuel Type")
        .reset_index(name="Vehicle Count")
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.pie(
        fuel_table["Vehicle Count"],
        labels=fuel_table["Fuel Type"],
        autopct="%1.1f%%",
        startangle=90,
        wedgeprops={"edgecolor": "white"}
    )

    ax.set_title("Fuel Type Distribution")

    plt.tight_layout()

    show_chart(
        fig,
        fuel_table,
        "The pie chart displays the percentage distribution "
        "of different fuel categories."
    )

st.divider()


# ==========================================================
# GRAPH 4: FUEL TYPE VS PRICE
# ==========================================================

st.header("4. Average Selling Price by Fuel Type")

if "fuel_type" in filtered_df.columns:

    fuel_price = (
        filtered_df.groupby("fuel_type")
        .agg(
            Average_Price=("selling_price", "mean"),
            Median_Price=("selling_price", "median"),
            Vehicle_Count=("selling_price", "count")
        )
        .sort_values(
            "Average_Price",
            ascending=False
        )
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=fuel_price,
        x="fuel_type",
        y="Average_Price",
        hue="fuel_type",
        legend=False,
        ax=ax
    )

    ax.set_title("Fuel Type vs Average Selling Price")
    ax.set_xlabel("Fuel Type")
    ax.set_ylabel("Average Price (₹)")

    plt.xticks(rotation=25)

    plt.tight_layout()

    show_chart(
        fig,
        fuel_price.round(2),
        "This graph compares the average prices of vehicles "
        "across different fuel categories."
    )

st.divider()


# ==========================================================
# GRAPH 5: TRANSMISSION VS PRICE
# ==========================================================

st.header("5. Transmission Type vs Selling Price")

if "transmission" in filtered_df.columns:

    transmission_table = (
        filtered_df.groupby("transmission")
        .agg(
            Average_Price=("selling_price", "mean"),
            Median_Price=("selling_price", "median"),
            Minimum_Price=("selling_price", "min"),
            Maximum_Price=("selling_price", "max"),
            Vehicle_Count=("selling_price", "count")
        )
        .reset_index()
        .sort_values(
            "Average_Price",
            ascending=False
        )
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.barplot(
        data=transmission_table,
        x="transmission",
        y="Average_Price",
        hue="transmission",
        legend=False,
        ax=ax
    )

    ax.set_title("Average Price by Transmission Type")
    ax.set_xlabel("Transmission")
    ax.set_ylabel("Average Selling Price (₹)")

    plt.tight_layout()

    show_chart(
        fig,
        transmission_table.round(2),
        "This graph compares the average selling prices "
        "of different transmission categories."
    )

st.divider()


# ==========================================================
# GRAPH 6: MODEL YEAR VS PRICE
# ==========================================================

st.header("6. Manufacturing Year vs Selling Price")

if "model_year" in filtered_df.columns:

    year_df = filtered_df.dropna(
        subset=["model_year", "selling_price"]
    )

    year_table = (
        year_df.groupby("model_year")
        .agg(
            Average_Price=("selling_price", "mean"),
            Vehicle_Count=("selling_price", "count")
        )
        .reset_index()
        .sort_values("model_year")
    )

    if not year_table.empty:

        fig, ax = plt.subplots(figsize=(11, 5))

        sns.lineplot(
            data=year_table,
            x="model_year",
            y="Average_Price",
            marker="o",
            linewidth=2,
            ax=ax
        )

        ax.set_title(
            "Manufacturing Year vs Average Selling Price"
        )

        ax.set_xlabel("Manufacturing Year")
        ax.set_ylabel("Average Price (₹)")

        plt.tight_layout()

        show_chart(
            fig,
            year_table.round(2),
            "This graph shows the relationship between "
            "vehicle manufacturing year and average selling price."
        )

st.divider()


# ==========================================================
# GRAPH 7: MILEAGE VS PRICE
# ==========================================================

st.header("7. Mileage vs Selling Price")

if "mileage" in filtered_df.columns:

    mileage_df = filtered_df.dropna(
        subset=["mileage", "selling_price"]
    ).copy()

    mileage_df = mileage_df[
        (mileage_df["mileage"] > 0) &
        (mileage_df["selling_price"] > 0)
    ]

    c1, c2 = st.columns(2)

    c1.metric(
        "Valid Mileage Records",
        len(mileage_df)
    )

    c2.metric(
        "Missing Mileage Records",
        int(filtered_df["mileage"].isna().sum())
    )

    if len(mileage_df) >= 2:

        fig, ax = plt.subplots(figsize=(11, 6))

        sns.scatterplot(
            data=mileage_df,
            x="mileage",
            y="selling_price",
            alpha=0.55,
            s=55,
            ax=ax
        )

        ax.set_title("Mileage vs Automobile Selling Price")
        ax.set_xlabel("Mileage (Original Dataset Unit)")
        ax.set_ylabel("Selling Price (₹)")

        plt.tight_layout()

        mileage_corr = mileage_df[
            ["mileage", "selling_price"]
        ].corr().iloc[0, 1]

        mileage_table = mileage_df[
            ["mileage", "selling_price"]
        ].describe().round(2).reset_index()

        show_chart(
            fig,
            mileage_table,
            f"Mileage and selling price correlation: "
            f"{mileage_corr:.3f}. This indicates the strength "
            "and direction of their linear relationship."
        )

        st.metric(
            "Mileage vs Price Correlation",
            f"{mileage_corr:.3f}"
        )

        columns = [
            col for col in [
                "name",
                "model",
                "model_year",
                "mileage",
                "selling_price"
            ]
            if col in mileage_df.columns
        ]

        show_table(
            mileage_df[columns].head(100),
            "Mileage Supporting Vehicle Records"
        )

    else:

        st.warning(
            "Not enough valid mileage records to generate "
            "a meaningful graph. Check the original dataset."
        )

else:

    st.warning("Mileage column not found.")

st.divider()


# ==========================================================
# GRAPH 8: HORSEPOWER VS PRICE
# ==========================================================

st.header("8. Horsepower vs Selling Price")

if "horsepower" in filtered_df.columns:

    hp_df = filtered_df.dropna(
        subset=["horsepower", "selling_price"]
    ).copy()

    hp_df = hp_df[
        (hp_df["horsepower"] > 0) &
        (hp_df["selling_price"] > 0)
    ]

    if len(hp_df) >= 2:

        fig, ax = plt.subplots(figsize=(11, 6))

        sns.scatterplot(
            data=hp_df,
            x="horsepower",
            y="selling_price",
            alpha=0.55,
            s=55,
            ax=ax
        )

        ax.set_title("Horsepower vs Selling Price")
        ax.set_xlabel("Horsepower")
        ax.set_ylabel("Selling Price (₹)")

        plt.tight_layout()

        hp_corr = hp_df[
            ["horsepower", "selling_price"]
        ].corr().iloc[0, 1]

        hp_table = hp_df[
            ["horsepower", "selling_price"]
        ].describe().round(2).reset_index()

        show_chart(
            fig,
            hp_table,
            f"Horsepower and selling price correlation: "
            f"{hp_corr:.3f}. This analysis explores the "
            "relationship between vehicle power and price."
        )

st.divider()


# ==========================================================
# GRAPH 9: ENGINE CAPACITY VS PRICE
# ==========================================================

st.header("9. Engine Capacity vs Selling Price")

if "engine_capacity" in filtered_df.columns:

    engine_df = filtered_df.dropna(
        subset=["engine_capacity", "selling_price"]
    ).copy()

    engine_df = engine_df[
        (engine_df["engine_capacity"] > 0) &
        (engine_df["selling_price"] > 0)
    ]

    if len(engine_df) >= 2:

        fig, ax = plt.subplots(figsize=(11, 6))

        sns.scatterplot(
            data=engine_df,
            x="engine_capacity",
            y="selling_price",
            alpha=0.55,
            s=55,
            ax=ax
        )

        ax.set_title("Engine Capacity vs Selling Price")
        ax.set_xlabel("Engine Capacity (CC)")
        ax.set_ylabel("Selling Price (₹)")

        plt.tight_layout()

        engine_corr = engine_df[
            ["engine_capacity", "selling_price"]
        ].corr().iloc[0, 1]

        engine_table = engine_df[
            ["engine_capacity", "selling_price"]
        ].describe().round(2).reset_index()

        show_chart(
            fig,
            engine_table,
            f"Engine capacity and selling price correlation: "
            f"{engine_corr:.3f}. This examines the relationship "
            "between engine size and vehicle value."
        )

st.divider()


# ==========================================================
# GRAPH 10: ACCIDENT HISTORY VS PRICE
# ==========================================================

st.header("10. Accident History vs Selling Price")

if "accident" in filtered_df.columns:

    accident_df = filtered_df.dropna(
        subset=["accident", "selling_price"]
    ).copy()

    accident_table = (
        accident_df.groupby("accident")
        .agg(
            Average_Price=("selling_price", "mean"),
            Median_Price=("selling_price", "median"),
            Vehicle_Count=("selling_price", "count")
        )
        .reset_index()
        .sort_values(
            "Average_Price",
            ascending=False
        )
    )

    if not accident_table.empty:

        fig, ax = plt.subplots(figsize=(10, 5))

        sns.barplot(
            data=accident_table,
            x="accident",
            y="Average_Price",
            hue="accident",
            legend=False,
            ax=ax
        )

        ax.set_title(
            "Accident History vs Average Selling Price"
        )

        ax.set_xlabel("Accident History")
        ax.set_ylabel("Average Selling Price (₹)")

        plt.xticks(rotation=20)

        plt.tight_layout()

        show_chart(
            fig,
            accident_table.round(2),
            "This graph compares average vehicle prices "
            "across the accident-history categories."
        )

st.divider()


# ==========================================================
# 11. CORRELATION HEATMAP
# ==========================================================

st.header("📈 Numerical Correlation Analysis")

numeric_data = filtered_df.select_dtypes(
    include=np.number
)

if numeric_data.shape[1] >= 2:

    correlation_matrix = numeric_data.corr()

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
        ax=ax
    )

    ax.set_title(
        "Automobile Feature Correlation Matrix"
    )

    plt.tight_layout()

    st.pyplot(fig, use_container_width=True)

    plt.close(fig)

    show_table(
        correlation_matrix.round(3).reset_index(),
        "Correlation Matrix Table"
    )


# ==========================================================
# 12. COMPLETE DATASET TABLE
# ==========================================================

st.divider()

st.header("📋 Complete Automobile Dataset")

st.write(
    "Explore the automobile dataset after applying filters."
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


# ==========================================================
# 13. FINAL PROJECT SUMMARY
# ==========================================================

st.divider()

st.header("📝 Project Summary")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Vehicles Analyzed",
    f"{len(filtered_df):,}"
)

c2.metric(
    "Average Selling Price",
    money(filtered_df["selling_price"].mean())
)

c3.metric(
    "Median Selling Price",
    money(filtered_df["selling_price"].median())
)

st.markdown("""
### Key Areas of Analysis

1. Automobile selling price distribution
2. Brand-wise price comparison
3. Fuel type distribution
4. Fuel type and selling price comparison
5. Transmission and selling price comparison
6. Manufacturing year trends
7. Mileage and selling price relationship
8. Horsepower and selling price relationship
9. Engine capacity and selling price relationship
10. Accident history and selling price comparison

The dashboard provides a comprehensive overview of
automobile pricing and vehicle characteristics.
""")

st.success(
    "Automobile Sales Analysis Dashboard Loaded Successfully!"
)

st.caption(
    "Automobile Sales and Price Analysis | Data Analytics Project"
)
