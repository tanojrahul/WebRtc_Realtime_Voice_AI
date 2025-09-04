import asyncio
import json
from fastapi import FastAPI, WebSocket
from fastapi.responses import HTMLResponse
from aiortc import RTCPeerConnection, RTCSessionDescription, MediaStreamTrack
from aiortc.contrib.media import MediaBlackhole
from server.webrtc.audio_track import IncomingAudioTrack
from server.ai_pipeline.pipeline import AIPipeline

app = FastAPI()
pipeline = AIPipeline()

html = """<html><body><h1>WebRTC Endpoint Running</h1></body></html>"""

@app.get("/")
async def index():
    return HTMLResponse(html)

pcs = set()

@app.post("/offer")
async def offer(sdp: dict):
    offer = RTCSessionDescription(sdp=sdp["sdp"], type=sdp["type"])  # expects {'sdp':..., 'type': 'offer'}
    pc = RTCPeerConnection()
    pcs.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        if pc.connectionState in ("failed", "closed", "disconnected"):
            await pc.close()
            pcs.discard(pc)

    incoming_audio_track = IncomingAudioTrack(pipeline)

    @pc.on("track")
    async def on_track(track: MediaStreamTrack):
        if track.kind == "audio":
            incoming_audio_track.set_source(track)
        else:
            # Consume but ignore non-audio tracks
            MediaBlackhole().addTrack(track)

    # Outgoing synthesized audio track
    pc.addTrack(incoming_audio_track)

    await pc.setRemoteDescription(offer)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}

@app.on_event("shutdown")
async def on_shutdown():
    cors = [pc.close() for pc in pcs]
    await asyncio.gather(*cors)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
