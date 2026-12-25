# Baku Real Estate Intelligence

**How accurately can a model reconstruct a 2023 apartment asking price from the listing details?** XGBoost reduced mean absolute error from 80,830 to 25,726 AZN on 3,645 held-out listings. The public estimator uses a compact CatBoost model.

[**Try the live estimator**](https://turqan-data-lab.vercel.app/#baku) · [API docs](https://turqan-data-lab.vercel.app/api/docs) · [Training code](train.py) · [Full results](public/results.json)

[![Screenshot of the apartment controls, price estimate and test errors](screens/baku.jpg)](https://turqan-data-lab.vercel.app/#baku)

## Business problem and scope

A listing site could use a historical reference price to flag unusual asking prices for review. This experiment covers 12 location labels in one snapshot. It cannot establish a current market value, a sale price or a lending decision.

**My contribution** · Portfolio project developed with AI assistance. The work covers data selection, feature design, grouped model evaluation, deployment and test cases. The original listing collection belongs to the dataset publisher.

## Dataset and exploratory analysis

[Azad Shahvaladov · Apartment Prices for Azerbaijan Market](https://www.kaggle.com/datasets/azadshahvaladov/apartment-prices-for-azerbaijan-market) · Kaggle version 4 · September 2023 · listed as CC0. Download the original ZIP to reproduce. The repository contains derived model parameters and aggregate results.

| Stage | Rows | Reason |
| --- | ---: | --- |
| Raw | 39,302 | Drop the exported row index |
| Unique records | 34,814 | Remove identical rows |
| In scope | 18,332 | 35–200 m², 1–5 rooms, valid floor within a 1–30 storey building, positive price, 12 most frequent locations |

The median area is 100 m². Asking prices span 122,000 to 366,975 AZN between the 10th and 90th percentiles. Location labels mix districts and metro stops. Frequent labels were selected across the snapshot before splitting, so the experiment concerns this fixed coverage.

## Architecture

```mermaid
flowchart TD
A[Versioned CSV] --> B[Clean and group listings]
B --> C[Validation search]
C --> D[Refit both models]
D --> E[Holdout errors and SHAP]
D --> F[Compact CatBoost trees]
F --> G[Browser estimator]
F --> H[FastAPI and Streamlit]
```

Area per room and relative floor supplement eight numeric or binary attributes and 12 one-hot location indicators. Group keys use location, building type, room count, floor, building height and rounded area. This reduces overlap from very similar ads. Without property IDs or dates it cannot guarantee independence or temporal generalization.

## Model comparison

Fit log prices on 11,711 examples. Select depth 4, 6 or 8 separately for each family using MAE in AZN on 2,976 validation examples. Both chose depth 8 at 120 rounds and a learning rate of 0.09. Refit on 14,687 rows before evaluating the untouched groups.

| Model | MAE (AZN) | Median absolute error | 90th percentile error | R² |
| --- | ---: | ---: | ---: | ---: |
| Training median | 80,830 | 65,000 | 150,000 | −0.0457 |
| CatBoost | 28,214 | 17,838 | 60,119 | 0.7665 |
| XGBoost | **25,726** | **15,216** | **57,005** | **0.7856** |

**Serving trade-off** · XGBoost wins on error. CatBoost’s symmetric trees let the browser run the estimate locally without native libraries. The [Python scorer](engine.py) reproduced native CatBoost predictions within 0.10 AZN on every test row. The 90th percentile is a historical error statistic, not a confidence interval for an individual listing.

**SHAP** · CatBoost TreeSHAP ranks area first by mean absolute contribution (0.218 log-price units). The training script verifies that contributions plus the baseline recover each log prediction. The [audit file](public/results.json) includes one example and errors by location. The 28 May label has a mean absolute error of 45,371 AZN. Model contributions do not establish causality.

## Reproduction and deployment

Use Python 3.12 on Linux x86-64. The training command checks the decompressed CSV digest. Run from the repository root.

```sh
python -m pip install -r research.txt
python train.py /path/to/archive.zip
python -m unittest -v
streamlit run dashboard.py
```

The committed model also works without retraining. Start the API with `uvicorn api.index:app --port 8000` or use the [Dockerfile](Dockerfile).

```sh
docker build -t baku-api .
docker run --rm -p 8000:8000 baku-api
```

The Vercel deployment serves [the static interface](public/index.html) and [FastAPI](api/index.py). The Streamlit dashboard is a separate local interface. The browser computes estimates locally. Use the API directly for integration tests.

```sh
curl https://turqan-data-lab.vercel.app/api/predict -H 'Content-Type: application/json' -d '{"zone":"28 May m.","area":95,"rooms":3,"level":5,"levels":16,"new":true,"repaired":true,"deed":true,"mortgage":true}'
```

## Monitoring and next steps

POST 30–2,000 area values as an `areas` array to `/api/monitor`. It flags an absolute mean shift of at least half a training standard deviation. This is an on-demand diagnostic with a heuristic threshold. It stores no history and cannot detect target drift. Next steps are timestamped holdouts, property-level matching, a comparison of serving latency and periodic evaluation against newly observed prices.
