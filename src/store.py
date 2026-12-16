import json
import os
import sqlite3
from threading import Lock
from typing import Any

class RunStore:
    def __init__(self,path:str):
        self.path=path;self.lock=Lock();os.makedirs(os.path.dirname(os.path.abspath(path)),exist_ok=True)
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, created_at REAL NOT NULL, updated_at REAL NOT NULL, status TEXT NOT NULL, config TEXT NOT NULL, progress TEXT NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS runs_created ON runs(created_at DESC)")

    def connect(self):
        db=sqlite3.connect(self.path,timeout=10);db.execute("PRAGMA journal_mode=WAL");db.execute("PRAGMA busy_timeout=10000");return db

    def create(self,run:dict[str,Any])->None:
        with self.lock,self.connect() as db:db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?)",(run["run_id"],run["created_at"],run["updated_at"],run["status"],json.dumps(run["config"]),json.dumps(run["progress"])))

    def update(self,run_id:str,status:str,progress:dict[str,Any])->None:
        with self.lock,self.connect() as db:db.execute("UPDATE runs SET updated_at=?,status=?,progress=? WHERE run_id=?",(progress["updated_at"],status,json.dumps(progress),run_id))

    def get(self,run_id:str)->dict[str,Any]|None:
        with self.lock,self.connect() as db:row=db.execute("SELECT run_id,created_at,updated_at,status,config,progress FROM runs WHERE run_id=?",(run_id,)).fetchone()
        if not row:return None
        return {"run_id":row[0],"created_at":row[1],"updated_at":row[2],"status":row[3],"config":json.loads(row[4]),**json.loads(row[5])}

    def recent(self,limit:int=20)->list[dict[str,Any]]:
        with self.lock,self.connect() as db:ids=[r[0] for r in db.execute("SELECT run_id FROM runs ORDER BY created_at DESC LIMIT ?",(limit,)).fetchall()]
        return [self.get(run_id) for run_id in ids]
