import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.title("Generalized Bass Model - Increasing Ad Spend")

# File upload
uploaded_file = st.file_uploader("Upload your sales CSV file", type=["csv"])
if uploaded_file is not None:
    sales = pd.read_csv(uploaded_file)
    if 'sales' not in sales.columns:
        st.error("CSV must contain a 'sales' column.")
    else:
        st.sidebar.header("Forecast Parameters")
        future_periods = st.sidebar.slider("Number of future periods", 10, 100, 50)
        ad_spend_min = st.sidebar.slider("Minimum Ad Spend", 1000, 10000, 4000, 100)
        ad_spend_max = st.sidebar.slider("Maximum Ad Spend", 1000, 10000, 8000, 100)

        np.random.seed(42)
        sales['ads_spend'] = np.random.randint(4000, 8000, size=len(sales))

        sales['cumsales'] = sales['sales'].cumsum()
        sales['cumsales_1'] = [0] + list(sales['cumsales'].values[:-1])
        sales['cumsales2_1'] = sales['cumsales_1'] ** 2

        X = sales[['cumsales_1', 'cumsales2_1', 'ads_spend']]
        y = sales['sales']
        lr = LinearRegression()
        lr.fit(X, y)

        a = lr.intercept_
        b1, b2, b3 = lr.coef_

        st.latex(f"Sales_t = {a:.3f} + {b1:.3f} \, C_{{t-1}} + {b2:.5f} \, C_{{t-1}}^2 + {b3:.5f} \, Ads_t")

        forecast_ads_spend = np.linspace(ad_spend_min, ad_spend_max, future_periods)
        forecast_sales = np.zeros(future_periods)
        forecast_cumsales = np.zeros(future_periods + 1)

        for t in range(future_periods):
            forecast_sales[t] = a + b1 * forecast_cumsales[t] + b2 * forecast_cumsales[t]**2 + b3 * forecast_ads_spend[t]
            forecast_cumsales[t + 1] = forecast_cumsales[t] + forecast_sales[t]

        forecast_df = pd.DataFrame({
            't': range(1, future_periods + 1),
            'ads_spend': forecast_ads_spend,
            'forecast_sales': forecast_sales,
            'forecast_cumsales': forecast_cumsales[1:]
        })

        st.line_chart(forecast_df[['forecast_sales']])
        st.line_chart(forecast_df[['forecast_cumsales']])
        st.dataframe(forecast_df)
else:
    st.info("Please upload a CSV file with a 'sales' column.")
