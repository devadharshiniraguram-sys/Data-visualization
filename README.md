# InsightBI — Interactive Data Visualization & Analytics Dashboard

A Power BI-inspired Python web application built with **Streamlit, Pandas, NumPy, Matplotlib, Seaborn, and Plotly** that transforms raw CSV and Excel datasets into interactive dashboards, cleaned tables, exploratory statistics, automated insights, and downloadable business reports.

## Project Structure

```text
├── app.py                # Main Streamlit dashboard & Power BI-style UI
├── data_loader.py        # CSV/Excel upload, encoding fallback, schema & date detection
├── data_cleaning.py      # Missing value handling, duplicate detection & cleaning pipeline
├── data_analysis.py      # Descriptive stats (mean, median, mode, min, max), correlations & filtering
├── visualizations.py     # 8 interactive Plotly charts, Matplotlib PNG export & auto-recommendation
├── insights.py           # Automated insight engine & AI data storytelling report generator
├── requirements.txt      # Python dependencies
└── .streamlit/
    └── config.toml       # Power BI-inspired light theme configuration
```

## Key Features

- **Data Upload:** Upload `.csv`, `.xlsx`, or `.xls` files (including multi-sheet Excel selection) with automatic schema, data type, size, and date column detection.
- **Data Cleaning:** Inspect missing value percentages and duplicate records; drop duplicates, fill missing values (Mean/Median/Mode/Custom/Forward/Backward Fill), trim whitespace, and standardize column names.
- **Exploratory Data Analysis:** Compute mean, median, mode, standard deviation, quartiles, min, max, skewness, categorical frequencies, and Pearson/Spearman/Kendall correlation matrices.
- **8+ Interactive Visualizations:** Bar Chart, Line Chart, Pie/Donut Chart, Scatter Plot (with trendline), Histogram, Box Plot, Correlation Heatmap, and Area Chart.
- **Portfolio Standout Features:**
  - **Auto Chart Recommendation** based on column data types and cardinality.
  - **AI-Powered Chart Explanations** summarizing what each chart reveals in plain English.
  - **AI Data Storytelling** converting statistics and patterns into an executive Markdown/Text report.
- **Export & Reports:** Download cleaned data as CSV or multi-sheet Excel (`.xlsx`), export charts as high-res PNG images or interactive HTML, and download the full summary report.

## How to Run in VS Code

1. Open this project folder in **VS Code**.
2. Open the integrated terminal (`Ctrl + ~`) and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit web application:
   ```bash
   streamlit run app.py
   ```
   *(If Windows Application Control blocks `streamlit.exe`, run `python -m streamlit run app.py` instead.)*
4. Open the local URL shown in the terminal (by default `http://localhost:8501`).
