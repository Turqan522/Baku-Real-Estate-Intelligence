import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'public'
MODEL = json.loads((ROOT/'model.json').read_text())


def predict(row):
    score = MODEL['bias']
    for splits, leaves in MODEL['trees']:
        index = sum(1 << i for i, (col, border) in enumerate(splits) if row[col] > border)
        score += leaves[index]
    return math.exp(score)


def features(zone, area, rooms, level, levels, new, repaired, deed, mortgage):
    if zone not in MODEL['zones'] or not 35 <= area <= 200 or not 1 <= rooms <= 5 or not 1 <= level <= levels <= 30:
        raise ValueError('Outside the supported area, room or floor range')
    return [area, rooms, level, levels, new, repaired, deed, mortgage, level/levels, area/rooms,
            *[int(z == zone) for z in MODEL['zones']]]
