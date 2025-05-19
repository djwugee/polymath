from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from polymath import read_library # Assuming polymath.py is importable

app = FastAPI()

templates = Jinja2Templates(directory="templates")

@app.get("/")
async def root():
    return {"message": "Polymath API"}

@app.get("/library")
async def get_library(request: Request):
    videos_data = read_library()
    # If Video objects are not directly serializable in templates,
    # you might need to convert them to dicts:
    # videos_data = [video.__dict__ for video in videos_data]
    return templates.TemplateResponse("library.html", {"request": request, "videos": videos_data})

@app.get("/add-song-ui/")
async def add_song_ui(request: Request):
    return templates.TemplateResponse("add_song.html", {"request": request})
