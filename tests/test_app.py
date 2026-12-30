import tempfile, unittest
from pathlib import Path
from fastapi.testclient import TestClient
import app
from nlu import parse

class TestNLU(unittest.TestCase):
    def test_extraction(self):
        cases=[
          ("beli kopi 4rb pake gopay","expense",4000),
          ("toko jual barang 150rb","income",150000),
          ("jajan bakso goceng","expense",5000),
          ("beli laptop 1,5 juta","expense",1500000),
          ("bayar listrik Rp150.000","expense",150000),
          ("bayar utang 50rb","debt",50000),
          ("beli barang 100rb tapi bayar setengah","debt",100000),
          ("saldo sekarang berapa","balance",None),
          ("pindahin 100rb dari cash ke gopay","transfer",100000),
          ("beli barang 40rb dan 20rb","expense",None),
          ("laporan bulan ini","report",None),
        ]
        for message, intent, amount in cases:
            with self.subTest(message=message):
                p=parse(message)
                self.assertEqual(p["intent"],intent); self.assertEqual(p["amount"],amount)

class TestAPI(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.original=app.DB; app.DB=Path(self.temp.name)/'test.db'
        self.client=TestClient(app.app)
    def tearDown(self):
        self.client.close(); app.DB=self.original; self.temp.cleanup()
    def test_flow(self):
        c=self.client
        self.assertEqual(c.get('/').status_code,200)
        self.assertEqual(c.post('/api/parse',json={"message":"beli kopi 4rb"}).json()["amount"],4000)
        self.assertEqual(c.get('/api/entries').json()["expense"],0)
        record={"workspace":"personal","kind":"expense","amount":4000,"wallet":"cash","category":"Makanan","description":"Kopi"}
        r=c.post('/api/entries',json=record)
        self.assertEqual(r.status_code,201); id=r.json()["id"]
        self.assertEqual(c.get('/api/entries').json()["balance"],-4000)
        self.assertEqual(c.get('/api/entries?workspace=business').json()["balance"],0)
        self.assertEqual(c.post('/api/entries',json={**record,"amount":-1}).status_code,422)
        self.assertEqual(c.post('/api/entries',json={**record,"amount":1.2}).status_code,422)
        self.assertTrue(c.delete(f'/api/entries/{id}').json()["voided"])
        self.assertEqual(c.get('/api/entries').json()["balance"],0)
if __name__=='__main__': unittest.main()
