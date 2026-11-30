# CSV Doctor  

**A lightweight Streamlit app that lets you upload a CSV, explore it with quick EDA, clean it with one‑click options, download the cleaned version, and get algorithm suggestions.**  

---  

## Features  

| Category | Details |
|----------|---------|
| **Data loading** | `core.read_any()` reads CSV files with UTF‑8 or Latin‑1 encoding automatically. |
| **Automatic preparation** | `basic_prep()` strips whitespace, normalises column names to *snake_case*, treats common missing tokens (`"", "na", "n/a", "nan", "null", "none", "?", "-", "--", "missing"`), and converts numeric‑looking text to proper numbers. |
| **Cleaning options (sidebar)** | • Rename columns to snake_case  <br> • Remove duplicate rows  <br> • Drop constant / ID‑like columns  <br> • Drop columns whose missing‑value percentage exceeds a user‑defined threshold  <br> • Impute numeric missing values (`median` or `mean`)  <br> • Impute categorical missing values (`mode` or `"Unknown"`)  <br> • Outlier handling via IQR (none / clip / drop rows)  <br> • Expand date columns into year / month / day features  <br> • Text column cleaning  <br> • Categorical encoding (`None`, `Label`, `One‑hot (≤15 unique) + Label`)  <br> • Feature scaling (`None`, `Standard (z‑score)`, `MinMax`) |
| **Exploratory Data Analysis** | Interactive Plotly charts generated on‑the‑fly (via Streamlit). |
| **Algorithm suggestions** | Based on the detected problem type, the app lists possible tasks: `Auto`, `Classification`, `Regression`, `Time series forecasting`, `NLP classification`, `NLP regression`, `Clustering / Anomaly detection`. |
| **Download** | Export the cleaned DataFrame as a CSV file. |

---  

## Tech Stack  

| Layer | Technology |
|-------|------------|
| **Language** | Python 3.10+ |
| **Web framework** | Streamlit (≥ 1.36) |
| **Data handling** | Pandas (≥ 2.0), NumPy |
| **Visualization** | Plotly Express |
| **Packaging** | `requirements.txt` |

---  

## Setup  

```bash
# 1. Clone the repository
git clone https://github.com/rajatcse9-a11y/CSV_Docter.git
cd CSV_Doctor

# 2. Create a virtual environment (optional but recommended)
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---  

## Usage  

```bash
# Run the Streamlit app
streamlit run app.py
```

1. Open the URL shown in the terminal (usually `http://localhost:8501`).  
2. Upload a CSV file using the file‑uploader in the main area.  
3. Explore the automatic EDA visualizations.  
4. In the **Cleaning options** sidebar, toggle the desired preprocessing steps.  
5. After cleaning, download the processed CSV.  
6. Review the suggested machine‑learning tasks at the bottom of the page.  

---  

## License  

This project is open‑source and available under the MIT License.  
