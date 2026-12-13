# Saudi Arabia Used Cars – AI305 Course Project (Fall 2026)

Machine learning on 8,032 used-car listings from syarah.com: data exploration, price prediction
(regression), classification of two categorical attributes, and deployment of the best models as a
Dockerized Flask API.

**Group (LB04, Instructor: Zainab Abdulhadi):** Reem Abdulsalam · Aisha Mohammed · [Name 3] · Lamar Shalabi

## Repository structure

```
├── app.py                 Flask app (Task 4)
├── preprocessing.py       Preprocessing shared by the app and the saved models
├── requirements.txt       Exact library versions used to train the models
├── Dockerfile
├── models/
│   ├── regression_price.joblib        Best regression model (Random Forest) + encoders + scaler
│   ├── classifier_Gear_Type.joblib    Best classifier for Gear_Type (Random Forest pipeline)
│   └── classifier_Options.joblib      Best classifier for Options (Random Forest pipeline)
├── notebooks/
│   ├── 01_task1_data_exploration.ipynb
│   ├── 02_task2_regression.ipynb
│   └── 03_task3_classification.ipynb
├── data/                  train.csv / test.csv (80/20 split from Task 1, random_state=42)
├── figures/               Result tables and plots used in the report
├── screenshots/           Docker build, endpoint tests and container logs
└── tests/                 test_api.py and sample JSON requests
```

Note: Task 2 reads the split as `trainP.csv` / `testP.csv`; they are the same files as `data/train.csv` / `data/test.csv`.

## Results summary

| Task | Best model | Test result |
|---|---|---|
| Regression (Price) | Random Forest | MAE 17,739 SAR · RMSE 42,632 SAR · R² 0.707 |
| Classification (Gear_Type) | Random Forest | Accuracy 0.958 · Macro-F1 0.905 |
| Classification (Options) | Random Forest | Accuracy 0.589 · Macro-F1 0.572 |

## Run with Docker

```bash
docker build -t car-price-api .
docker run -d -p 5000:5000 --name car-api car-price-api
python tests/test_api.py          # calls all routes
docker logs car-api               # container logs
```

Stop and remove: `docker rm -f car-api`

## Run without Docker

```bash
pip install -r requirements.txt
python app.py
```

## API

| Method | Route | Model | Input fields |
|---|---|---|---|
| GET | `/` | – | Health check, lists the fields of each route |
| POST | `/predict/price` | Random Forest regressor | Year, Engine_Size, Mileage, Make, Type, Origin, Color, Options, Fuel_Type, Gear_Type, Region |
| POST | `/predict/gear_type` | Random Forest classifier | Make, Type, Year, Origin, Color, Options, Engine_Size, Fuel_Type, Mileage, Region, Price, Negotiable |
| POST | `/predict/options` | Random Forest classifier | Make, Type, Year, Origin, Color, Engine_Size, Fuel_Type, Gear_Type, Mileage, Region, Price, Negotiable |

Each POST route takes one car (JSON object) or several cars (JSON list). A missing field returns HTTP 400.

Example:

```bash
curl -X POST http://localhost:5000/predict/price -H "Content-Type: application/json" \
     -d '{"Make":"Toyota","Type":"Camry","Year":2018,"Origin":"Saudi","Color":"White","Options":"Semi Full",
          "Engine_Size":2.5,"Fuel_Type":"Gas","Gear_Type":"Automatic","Mileage":95000,"Region":"Riyadh"}'
# {"predicted_price_SAR": 70010}

curl -X POST http://localhost:5000/predict/gear_type -H "Content-Type: application/json" -d @tests/sample_gear_type.json
# {"prediction": "Manual", "probabilities": {"Automatic": 0.07, "Manual": 0.93}}
```

## Dataset

turkibintalib, *Saudi Arabia Used Cars Dataset*, Kaggle:
https://www.kaggle.com/datasets/turkibintalib/saudi-arabia-used-cars-dataset
