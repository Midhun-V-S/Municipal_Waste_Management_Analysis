import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

from pathlib import Path
st.set_page_config(
    page_title="Municipal Waste Analytics",
    page_icon="♻️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

@st.cache_data
def load_data():

    df = pd.read_csv(DATA_DIR / "Waste_Management_India_20K.csv")
    monthly_df = pd.read_csv(DATA_DIR / "monthly_waste_data.csv")
    forecast_df = pd.read_csv(DATA_DIR / "future_forecast.csv")

    monthly_df["Date"] = pd.to_datetime(monthly_df["Date"])
    forecast_df["Date"] = pd.to_datetime(forecast_df["Date"])

    return df, monthly_df, forecast_df


df, monthly_df, forecast_df = load_data()

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_DIR / "final_model.joblib")
    preprocessor = joblib.load(MODEL_DIR / "final_preprocessor.joblib")

    return model, preprocessor


final_model, final_preprocessor = load_model()

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #172033;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #263449;
}

[data-testid="stMetricLabel"] {
    color: #9ca3af;
}

[data-testid="stMetricValue"] {
    color: #00D4AA;
}

h1, h2, h3 {
    color: #f8fafc;
}

.stButton > button {
    background-color: #00D4AA;
    color: #07111f;
    border-radius: 8px;
    border: none;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# SIDEBAR NAVIGATION
st.sidebar.markdown("# ♻️ Waste Analytics")
st.sidebar.caption("Municipal Waste Management System")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Exploratory Analysis",
        "Regional Analysis",
        "City Analysis",
        "ML Model Performance",
        "ML Prediction",
        "Future Forecasting",
        "Download Reports"
    ]
)

st.sidebar.markdown("---")
st.sidebar.metric("Cities Covered", df["City"].nunique())
st.sidebar.caption("India | Waste Analytics")

def format_number(value):
    return f"{value:,.2f}"
    
# 1.Overview
if page == "Overview":

    st.title("Municipal Waste Management Dashboard")
    st.caption("Analytics, Insights & Machine Learning Forecasting")

    st.markdown("---")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Total Cities", df["City"].nunique())

    c2.metric(
        "Avg Waste Generation",
        f"{df['Daily_Waste_Generation_Tons'].mean():,.2f} tons/day"
    )

    c3.metric(
        "Collection Efficiency",
        f"{df['Collection_Efficiency_Percentage'].mean():.2f}%"
    )

    c4.metric(
        "Recycling Rate",
        f"{df['Recycling_Rate'].mean():.2f}%"
    )

    c5.metric(
        "Segregation Rate",
        f"{df['Waste_Segregation_Rate'].mean():.2f}%"
    )

    st.markdown("---")

    left, right = st.columns(2)

    with left:

        st.subheader("Waste Generation by Region")

        regional = (
            df.groupby("Region")["Daily_Waste_Generation_Tons"]
            .mean()
            .reset_index()
        )

        fig = px.bar(
            regional,
            x="Region",
            y="Daily_Waste_Generation_Tons",
            color="Region",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        st.subheader("Waste Management Indicators")

        indicators = pd.DataFrame({
            "Indicator": [
                "Collection",
                "Recycling",
                "Segregation",
                "Composting"
            ],
            "Rate": [
                df["Collection_Efficiency_Percentage"].mean(),
                df["Recycling_Rate"].mean(),
                df["Waste_Segregation_Rate"].mean(),
                df["Composting_Rate"].mean()
            ]
        })

        fig = px.bar(
            indicators,
            x="Indicator",
            y="Rate",
            color="Indicator",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Historical Waste Generation Trend")

    trend = (
        monthly_df.groupby("Date")["Daily_Waste_Generation_Tons"]
        .mean()
        .reset_index()
    )

    fig = px.line(
        trend,
        x="Date",
        y="Daily_Waste_Generation_Tons",
        markers=True,
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)


# 2.EXPLORATORY ANALYSIS
elif page == "Exploratory Analysis":

    st.title("Exploratory Data Analysis")
    st.caption("Explore patterns and relationships in municipal waste data.")

    st.sidebar.subheader("Analysis Filters")

    regions = ["All"] + sorted(df["Region"].dropna().unique())

    region = st.sidebar.selectbox("Region", regions)

    filtered = df.copy()

    if region != "All":
        filtered = filtered[filtered["Region"] == region]

    cities = ["All"] + sorted(filtered["City"].dropna().unique())

    city = st.sidebar.selectbox("City", cities)

    if city != "All":
        filtered = filtered[filtered["City"] == city]

    years = sorted(filtered["Year"].dropna().unique())

    selected_years = st.sidebar.multiselect(
        "Years",
        years,
        default=years
    )

    filtered = filtered[filtered["Year"].isin(selected_years)]

    if filtered.empty:

        st.warning("No data available for these filters.")

    else:

        a, b, c, d = st.columns(4)

        a.metric("Records", f"{len(filtered):,}")

        b.metric(
            "Average Waste",
            f"{filtered['Daily_Waste_Generation_Tons'].mean():,.2f}"
        )

        c.metric(
            "Recycling Rate",
            f"{filtered['Recycling_Rate'].mean():.2f}%"
        )

        d.metric(
            "Collection Efficiency",
            f"{filtered['Collection_Efficiency_Percentage'].mean():.2f}%"
        )

        st.markdown("---")

        st.subheader("Waste Generation Distribution")

        fig = px.histogram(
            filtered,
            x="Daily_Waste_Generation_Tons",
            nbins=50,
            marginal="box",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Waste Generation by Waste Type")

        waste_type = (
            filtered.groupby("Waste_Type")[
                "Daily_Waste_Generation_Tons"
            ].mean().reset_index()
        )

        fig = px.bar(
            waste_type,
            x="Waste_Type",
            y="Daily_Waste_Generation_Tons",
            color="Waste_Type",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Correlation Heatmap")

        numerical_columns = [
            "Daily_Waste_Generation_Tons",
            "Waste_Per_Capita_KG",
            "Collection_Efficiency_Percentage",
            "Waste_Segregation_Rate",
            "Recycling_Rate",
            "Composting_Rate",
            "Landfill_Dependency_Rate",
            "Municipal_Efficiency_Score",
            "Sustainability_Index",
            "Population"
        ]

        corr = filtered[numerical_columns].corr()

        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Waste Generation vs Recycling")

        fig = px.scatter(
            filtered,
            x="Daily_Waste_Generation_Tons",
            y="Recycling_Rate",
            color="Region",
            hover_name="City",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

# 3. REGIONAL ANALYSIS
elif page == "Regional Analysis":

    st.title("Regional Waste Management Analysis")
    st.caption("Compare waste management performance across Indian regions.")

    regional = (
        df.groupby("Region")
        .agg(
            Average_Waste=("Daily_Waste_Generation_Tons", "mean"),
            Collection=("Collection_Efficiency_Percentage", "mean"),
            Recycling=("Recycling_Rate", "mean"),
            Segregation=("Waste_Segregation_Rate", "mean"),
            Sustainability=("Sustainability_Index", "mean"),
            Landfill=("Landfill_Dependency_Rate", "mean")
        )
        .reset_index()
    )

    st.subheader("Regional Performance Summary")

    st.dataframe(
        regional.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    metric = st.selectbox(
        "Choose Indicator",
        [
            "Average_Waste",
            "Collection",
            "Recycling",
            "Segregation",
            "Sustainability",
            "Landfill"
        ]
    )

    fig = px.bar(
        regional,
        x="Region",
        y=metric,
        color="Region",
        text_auto=".2f",
        template="plotly_dark",
        title=f"{metric} Across Regions"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Regional Indicator Comparison")

    comparison = regional.melt(
        id_vars="Region",
        value_vars=[
            "Collection",
            "Recycling",
            "Segregation",
            "Sustainability",
            "Landfill"
        ],
        var_name="Indicator",
        value_name="Value"
    )

    fig = px.bar(
        comparison,
        x="Region",
        y="Value",
        color="Indicator",
        barmode="group",
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Regional Sustainability")

    fig = px.pie(
        regional,
        names="Region",
        values="Sustainability",
        hole=0.5,
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

# 4. CITY ANALYSIS
elif page == "City Analysis":

    st.title("City-Level Waste Analysis")
    st.caption("Explore waste management performance of individual cities.")

    city = st.selectbox(
        "Select City",
        sorted(df["City"].dropna().unique())
    )

    city_df = df[df["City"] == city].copy()

    a, b, c, d = st.columns(4)

    a.metric(
        "Average Waste",
        f"{city_df['Daily_Waste_Generation_Tons'].mean():,.2f} tons/day"
    )

    b.metric(
        "Collection Efficiency",
        f"{city_df['Collection_Efficiency_Percentage'].mean():.2f}%"
    )

    c.metric(
        "Recycling Rate",
        f"{city_df['Recycling_Rate'].mean():.2f}%"
    )

    d.metric(
        "Sustainability",
        f"{city_df['Sustainability_Index'].mean():.2f}"
    )

    st.markdown("---")

    city_monthly = monthly_df[
        monthly_df["City"] == city
    ].sort_values("Date")

    st.subheader("Historical Waste Generation")

    fig = px.line(
        city_monthly,
        x="Date",
        y="Daily_Waste_Generation_Tons",
        markers=True,
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Waste Generation by Type")

    waste_type = (
        city_df.groupby("Waste_Type")[
            "Daily_Waste_Generation_Tons"
        ].mean().reset_index()
    )

    fig = px.pie(
        waste_type,
        names="Waste_Type",
        values="Daily_Waste_Generation_Tons",
        hole=0.4,
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("City Performance Indicators")

    indicators = pd.DataFrame({
        "Indicator": [
            "Collection Efficiency",
            "Recycling Rate",
            "Segregation Rate",
            "Composting Rate"
        ],
        "Value": [
            city_df["Collection_Efficiency_Percentage"].mean(),
            city_df["Recycling_Rate"].mean(),
            city_df["Waste_Segregation_Rate"].mean(),
            city_df["Composting_Rate"].mean()
        ]
    })

    fig = px.bar(
        indicators,
        x="Indicator",
        y="Value",
        color="Indicator",
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

# 5. ML MODEL PERFORMANCE
elif page == "ML Model Performance":

    st.title("Machine Learning Model Performance")

    st.caption(
        "Evaluation using chronological backtesting on 2025 data."
    )

    evaluation = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Random Forest",
            "Gradient Boosting",
            "XGBoost"
        ],
        "MAE": [
            189.9319,
            188.5339,
            189.7456,
            189.4246
        ],
        "RMSE": [
            430.6114,
            441.4943,
            436.2225,
            447.9304
        ],
        "R2": [
            0.6590,
            0.6416,
            0.6501,
            0.6311
        ]
    })

    st.subheader("Model Evaluation Results")

    st.dataframe(
        evaluation.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    a, b, c = st.columns(3)

    a.metric("Best MAE", "188.53", "Random Forest")

    b.metric("Best RMSE", "430.61", "Linear Regression")

    c.metric("Best R²", "0.6590", "Linear Regression")

    st.subheader("Model Comparison")

    selected_metric = st.selectbox(
        "Select Metric",
        ["MAE", "RMSE", "R2"]
    )

    fig = px.bar(
        evaluation,
        x="Model",
        y=selected_metric,
        color="Model",
        text_auto=".3f",
        template="plotly_dark",
        title=f"Model Comparison - {selected_metric}"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Linear Regression was selected for final forecasting because "
        "it achieved the best RMSE and R² in the 2025 backtest. "
        "Random Forest achieved the lowest MAE."
    )

    st.markdown("---")

    st.subheader("Final Trained Model")

    st.success("Linear Regression model loaded successfully.")

    st.write("Training records: 16,900")
    st.write("Forecast period: January–December 2027")
    st.write("Cities covered: 130")

# 6. ML PREDICTION
elif page == "ML Prediction":

    st.title("AI-Powered Waste Generation Prediction")

    st.caption(
        "Select an Indian city and forecast month to retrieve "
        "its machine-learning-generated prediction."
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    available_cities = sorted(
        forecast_df["City"].dropna().unique()
    )

    with col1:

        selected_city = st.selectbox(
            "Select City",
            available_cities
        )

    with col2:

        selected_year = st.selectbox(
            "Select Year",
            sorted(forecast_df["Date"].dt.year.unique())
        )

    available_months = sorted(
        forecast_df.loc[
            forecast_df["Date"].dt.year == selected_year,
            "Date"
        ].dt.month.unique()
    )

    month_names = {
        i: pd.Timestamp(year=2000, month=i, day=1).strftime("%B")
        for i in range(1, 13)
    }

    selected_month = st.selectbox(
        "Select Month",
        available_months,
        format_func=lambda x: month_names[x]
    )

    if st.button("Generate Prediction", use_container_width=True):

        result = forecast_df[
            (forecast_df["City"] == selected_city) &
            (forecast_df["Date"].dt.year == selected_year) &
            (forecast_df["Date"].dt.month == selected_month)
        ]

        if result.empty:

            st.error("No prediction found for this selection.")

        else:

            prediction = result[
                "Predicted_Waste_Generation"
            ].iloc[0]

            region = result["Region"].iloc[0]

            st.markdown("---")

            st.success("Prediction generated successfully!")

            st.markdown("### Predicted Daily Waste Generation")

            st.metric(
                label=f"{selected_city} | {month_names[selected_month]} {selected_year}",
                value=f"{prediction:,.2f} Tons/Day"
            )

            st.write(f"**Region:** {region}")

            st.info(
                "This prediction is retrieved from the recursive "
                "forecast generated using your trained Linear Regression model."
            )

            # Historical and forecast comparison

            historical = monthly_df[
                monthly_df["City"] == selected_city
            ].sort_values("Date")

            future = forecast_df[
                forecast_df["City"] == selected_city
            ].sort_values("Date")

            fig = px.line(
                historical,
                x="Date",
                y="Daily_Waste_Generation_Tons",
                title=f"Waste Generation Trend - {selected_city}",
                template="plotly_dark",
                markers=True
            )

            fig.add_scatter(
                x=future["Date"],
                y=future["Predicted_Waste_Generation"],
                mode="lines+markers",
                name="ML Forecast"
            )

            fig.add_vline(
                x="2027-01-01",
                line_dash="dash",
                line_color="orange"
            )

            st.plotly_chart(fig, use_container_width=True)

# 7. FUTURE FORECASTING
elif page == "Future Forecasting":

    st.title("Future Waste Generation Forecasting")

    st.caption(
        "Explore machine-learning-generated waste projections "
        "for 130 Indian cities."
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        regions = ["All"] + sorted(
            forecast_df["Region"].dropna().unique().tolist()
        )

        selected_region = st.selectbox(
            "Select Region",
            regions
        )

    if selected_region == "All":

        available_cities = sorted(
            forecast_df["City"].dropna().unique().tolist()
        )

    else:

        available_cities = sorted(
            forecast_df.loc[
                forecast_df["Region"] == selected_region,
                "City"
            ].dropna().unique().tolist()
        )

    with col2:

        selected_city = st.selectbox(
            "Select City",
            ["All"] + available_cities
        )

    filtered = forecast_df.copy()

    if selected_region != "All":

        filtered = filtered[
            filtered["Region"] == selected_region
        ]

    if selected_city != "All":

        filtered = filtered[
            filtered["City"] == selected_city
        ]

    if filtered.empty:

        st.warning("No forecast data available for this selection.")

    else:

        st.markdown("---")

        a, b, c = st.columns(3)

        a.metric(
            "Cities",
            filtered["City"].nunique()
        )

        b.metric(
            "Forecast Records",
            len(filtered)
        )

        c.metric(
            "Average Predicted Waste",
            f"{filtered['Predicted_Waste_Generation'].mean():,.2f} tons/day"
        )

        st.markdown("---")
        st.subheader("Monthly Waste Generation Forecast")

        monthly_forecast = (
            filtered.groupby("Date")[
                "Predicted_Waste_Generation"
            ]
            .mean()
            .reset_index()
        )

        fig = px.line(
            monthly_forecast,
            x="Date",
            y="Predicted_Waste_Generation",
            markers=True,
            template="plotly_dark",
            title="Monthly Predicted Waste Generation"
        )

        fig.update_layout(
            xaxis_title="Month",
            yaxis_title="Predicted Waste (Tons/Day)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )
        if selected_city == "All":

            st.subheader("City-Wise Forecast Comparison")

            city_forecast = (
                filtered.groupby("City")[
                    "Predicted_Waste_Generation"
                ]
                .mean()
                .reset_index()
                .sort_values(
                    "Predicted_Waste_Generation",
                    ascending=False
                )
            )

            fig = px.bar(
                city_forecast,
                x="City",
                y="Predicted_Waste_Generation",
                color="Predicted_Waste_Generation",
                color_continuous_scale="Teal",
                template="plotly_dark",
                title="Average Predicted Waste by City"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Forecast Data")

        st.dataframe(
            filtered.sort_values(["City", "Date"]),
            use_container_width=True,
            hide_index=True
        )
        st.download_button(
            "Download Filtered Forecast",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="filtered_waste_forecast.csv",
            mime="text/csv"
        )

# 8. DOWNLOAD REPORTS
elif page == "Download Reports":

    st.title("Download Reports & Datasets")

    st.caption(
        "Export analytical datasets and machine learning forecasts."
    )

    st.markdown("---")

    st.subheader("Available Downloads")

    st.download_button(
        "Download Original Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="Waste_Management_India_20K.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.download_button(
        "Download Historical Monthly Data",
        data=monthly_df.to_csv(index=False).encode("utf-8"),
        file_name="monthly_waste_data.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.download_button(
        "Download 2027 Forecast",
        data=forecast_df.to_csv(index=False).encode("utf-8"),
        file_name="future_waste_forecast_2027.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Download Model Evaluation")

    evaluation = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Random Forest",
            "Gradient Boosting",
            "XGBoost"
        ],
        "MAE": [189.9319, 188.5339, 189.7456, 189.4246],
        "RMSE": [430.6114, 441.4943, 436.2225, 447.9304],
        "R2": [0.6590, 0.6416, 0.6501, 0.6311]
    })

    st.download_button(
        "Download ML Model Evaluation",
        data=evaluation.to_csv(index=False).encode("utf-8"),
        file_name="model_evaluation.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.success("All dashboard sections are ready.")
