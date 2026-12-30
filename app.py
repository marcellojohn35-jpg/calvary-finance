"""Local-only single-user prototype; not production-authenticated."""
from pathlib import Path
from contextlib import closing
from datetime import datetime
import os, sqlite3
from typing import Literal
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from nlu import parse

ROOT=Path(__file__).parent
DB=Path(os.environ.get("CALVARY_DB",str(ROOT/"finance.db")))
app=FastAPI(title="Calvary Finance Local")
app.mount("/static",StaticFiles(directory=ROOT/"static"),name="static")

def connect():
    db=sqlite3.connect(DB); db.row_factory=sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS entries(id INTEGER PRIMARY KEY, workspace TEXT NOT NULL CHECK(workspace IN ('personal','business')), kind TEXT NOT NULL CHECK(kind IN ('income','expense')), amount INTEGER NOT NULL CHECK(amount>0), wallet TEXT NOT NULL, category TEXT NOT NULL, description TEXT NOT NULL, created_at TEXT NOT NULL, voided INTEGER DEFAULT 0)""")
    db.commit(); return db

class Message(BaseModel):
    message:str=Field(min_length=1,max_length=500)
class Entry(BaseModel):
    workspace:Literal["personal","business"]
    kind:Literal["income","expense"]
    amount:int=Field(gt=0,le=10**12,strict=True)
    wallet:str=Field(min_length=1,max_length=40)
    category:str=Field(min_length=1,max_length=80)
    description:str=Field(min_length=1,max_length=500)

@app.get("/")
def home(): return FileResponse(ROOT/"static/index.html")

@app.post("/api/parse")
def understand(msg:Message): return parse(msg.message)

@app.get("/api/entries")
def entries(workspace:Literal["personal","business"]="personal"):
    with closing(connect()) as db:
        rows=[dict(r) for r in db.execute("SELECT * FROM entries WHERE workspace=? AND voided=0 ORDER BY id DESC",(workspace,))]
    income=sum(r["amount"] for r in rows if r["kind"]=="income")
    expense=sum(r["amount"] for r in rows if r["kind"]=="expense")
    return dict(entries=rows,income=income,expense=expense,balance=income-expense)

@app.post("/api/entries",status_code=201)
def record(e:Entry):
    with closing(connect()) as db:
        with db:
            cur=db.execute("INSERT INTO entries(workspace,kind,amount,wallet,category,description,created_at) VALUES(?,?,?,?,?,?,?)",(e.workspace,e.kind,e.amount,e.wallet,e.category,e.description,datetime.now().astimezone().isoformat()))
        return {"id":cur.lastrowid}

@app.delete("/api/entries/{entry_id}")
def void(entry_id:int):
    with closing(connect()) as db:
        with db: cur=db.execute("UPDATE entries SET voided=1 WHERE id=? AND voided=0",(entry_id,))
        return {"voided":bool(cur.rowcount)}
