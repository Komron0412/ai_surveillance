
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from main import app


@app.websocket("/ws/camera/{camera_id}")
async def send_video(websocket: WebSocket):
    pass