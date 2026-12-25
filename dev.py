"""Run the site locally: python dev.py  ->  http://localhost:8000  (API docs at /api/docs)."""
import os
import uvicorn
from fastapi.responses import FileResponse
from api.index import app

ROOT = os.path.dirname(os.path.abspath(__file__))


@app.get("/")
def home():
    return FileResponse(os.path.join(ROOT, "index.html"))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
