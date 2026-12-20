# NYC Taxi Trip Duration

🇬🇧 English | [🇷🇺 Русский](README.ru.md)

Predicting the duration of a taxi trip in New York City from pickup/dropoff data ([Kaggle competition](https://www.kaggle.com/c/nyc-taxi-trip-duration)).

**Result:** Gradient Boosting — **RMSLE 0.39** on validation, median absolute error **1.8 min**.

**Stack:** Python · pandas · scikit-learn · seaborn · plotly

![Median trip duration by hour and day of week](heatmap_pickup_hours.png)

## Data

~1.46 M trips from January–June 2016, 11 source features: pickup/dropoff time and coordinates, number of passengers, vendor, store-and-forward flag. Target — `trip_duration` (seconds).

External data:
- US public holidays;
- OSRM routes (road distance, travel time, number of steps);
- hourly weather in NYC.

## Solution

1. **Feature engineering**
   - date and time: hour, day of week, holiday flag;
   - OSRM route features;
   - geographic: haversine distance and direction of travel;
   - KMeans clusters of pickup/dropoff coordinates;
   - weather (temperature, visibility, wind, precipitation, events), gaps filled with medians.
2. **Cleaning:** removed trips longer than 24 hours and trips with average speed above 300 km/h.
3. **EDA:** the target is log-transformed (`log(trip_duration + 1)`), so RMSE on it equals RMSLE. Checked distributions by vendor, hour, day of week and on the map.
4. **Preprocessing:** OneHotEncoder for categories, SelectKBest (25 features), MinMaxScaler, 67/33 hold-out split.
5. **Models:** linear models → trees → ensembles.

## Results (RMSLE, validation)

| Model | Train | Validation |
|---|---|---|
| Linear regression | 0.54 | 0.54 |
| Polynomial regression (degree 2) | 0.47 | 0.69 |
| Polynomial + Ridge (L2) | 0.48 | 0.48 |
| Decision tree (default) | 0.00 | 0.57 |
| Decision tree (tuned depth 10–13) | ~0.41 | 0.43 |
| Random forest | 0.40 | 0.42 |
| **Gradient boosting** | **0.37** | **0.39** |

- Polynomial regression and the default tree overfit; regularization and depth tuning fix it.
- Gradient boosting gives the best score: the median error is **1.8 minutes**.
- The submission for the Kaggle test set was made with gradient boosting.

## Run

```bash
pip install -r requirements.txt
jupyter notebook taxi_trip_duration.ipynb
```

Data files are not stored in the repository — download them from the Kaggle competition page.

## Structure

```
├── taxi_trip_duration.ipynb   # notebook: features, EDA, models
├── *.png                      # saved plots
└── requirements.txt
```
