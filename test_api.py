import unittest
from fastapi.testclient import TestClient
from api.index import app
from engine import MODEL, ROOT, predict
import json


class Checks(unittest.TestCase):
    client = TestClient(app)
    item = dict(zone=MODEL['zones'][0],area=95,rooms=3,level=5,levels=16,
                new=True,repaired=True,deed=True,mortgage=True)

    def test_inputs(self):
        for key, value in [('level',17),('rooms',0),('zone','unknown'),('area',201),('new','yes')]:
            self.assertEqual(self.client.post('/api/predict',json={**self.item,key:value}).status_code,422)

    def test_model(self):
        item = json.loads((ROOT/'results.json').read_text())['example']
        self.assertAlmostEqual(predict(item['features']),item['prediction'],places=2)
        self.assertGreater(self.client.post('/api/predict',json=self.item).json()['asking_price_azn'],0)

    def test_shift(self):
        for area, flag in [(104,False),(150,True)]:
            self.assertEqual(self.client.post('/api/monitor',json={'areas':[area]*40}).json()['review'],flag)
