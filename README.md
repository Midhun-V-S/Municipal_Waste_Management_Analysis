# Municipal Waste Management Analysis (India)

EDA + Machine Learning forecasting project on the waste management data of **130 Indian cities (2015-2026)**.

## What this project does

1. **EDA** - explores waste generation, collection efficiency, segregation, recycling, composting and landfill dependency across regions and cities.
2. **Machine Learning** - builds a monthly waste series for each city, creates lag / rolling / calendar features, and compares 4 models:
   Linear Regression, Random Forest, Gradient Boosting and XGBoost.
3. **Forecast** - the best model (Linear Regression) is retrained on all data and used to forecast the next 12 months (Nov 2026 - Oct 2027) for every city.

## Main findings

- Waste is very uneven: a few big cities (Mumbai, Delhi, Kolkata) produce most of it.
- Population is the strongest driver of waste (correlation 0.785).
- Waste has grown by roughly 27% from 2015 to 2026, while monthly and seasonal changes are small.
- Bigger city categories perform better (Metro > Tier-1 > Tier-2 > Tier-3).
- Northeast is the weakest region, with the highest landfill dependency.
- On the 2025 test set, Linear Regression had the best RMSE and R² (about 0.66). All four models performed very similarly.

## Files

| File | Description |
|---|---|
| `Municipal_Waste_Management_Analysis.ipynb` | Main notebook (EDA, ML, forecast, viva notes) |
| `Waste_Management_India_20K.csv` | Dataset (25,203 rows, 42 columns) |
| `future_forecast.csv` | 12-month forecast for all cities |
| `Municipal-Waste-Dashboard/` | Saved data and model files for the dashboard |
| `requirements.txt` | Python libraries needed |

## How to run

```bash
pip install -r requirements.txt
jupyter notebook
```

Open the notebook and use **Kernel -> Restart & Run All**. The notebook looks for the CSV at `D:\Waste_Management_India_20K.csv` first; if it is not there, it uses the CSV from the same folder as the notebook.

## Tools used

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost, Jupyter Notebook.

## Limitations

- The four models perform very similarly.
- Recursive forecasting adds up small errors, so later months are less reliable.
- The model only uses each city's own past waste values (no budget, weather or policy data).
