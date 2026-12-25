from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from engine import features, predict, MODEL, ROOT
import json
import logging

app = FastAPI(title='Baku · 2023 listing experiment', docs_url='/api/docs', openapi_url='/api/openapi.json')
REFERENCE = json.loads((ROOT/'results.json').read_text())['reference']


class Listing(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    zone: str = Field(max_length=64)
    area: float = Field(ge=35, le=200)
    rooms: int = Field(ge=1, le=5)
    level: int = Field(ge=1, le=30)
    levels: int = Field(ge=1, le=30)
    new: bool
    repaired: bool
    deed: bool
    mortgage: bool


@app.get('/api/health')
def health():
    return {'model':'catboost-v1', 'year':2023, 'zones':MODEL['zones']}


@app.post('/api/predict')
def estimate(item: Listing):
    try:
        value = round(predict(features(**item.model_dump())))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    logging.getLogger('uvicorn.error').info('catboost-v1 inference completed')
    return {'asking_price_azn': value, 'year':2023, 'model':'catboost-v1'}


class Batch(BaseModel):
    areas: list[float] = Field(min_length=30, max_length=2000)


@app.post('/api/monitor')
def drift(batch: Batch):
    if not all(35 <= a <= 200 for a in batch.areas):
        raise HTTPException(422, 'Out of range')
    shift = (sum(batch.areas)/len(batch.areas)-REFERENCE['area_mean'])/REFERENCE['area_sd']
    return {'n':len(batch.areas), 'standardized_mean_shift':round(shift,3),
            'review':abs(shift) >= .5}
