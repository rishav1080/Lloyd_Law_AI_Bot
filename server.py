"""Inbound/server.py"""
import os
from urllib.parse import quote
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import Response
from loguru import logger
from dotenv import load_dotenv
import uvicorn
from pipecat.runner.types import WebSocketRunnerArguments
# Import bot from bot_speed
from bot_realtime import bot
from call_data import (store_exotel, get_exotel_data, _CALLS, store_inbound_call,
                       get_inbound_call, _INBOUND_CALLS, _CURRENT_INBOUND_CALL,
                       wait_for_exotel_data)



print(" Inside Inbound USING SERVER FILE:", os.path.abspath(__file__))

load_dotenv(override=True)

app = FastAPI(title="Inbound Call Handler")

# ... (Inbound endpoint / webhook remains commented out) ...

@app.get("/")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "bot_file": "bot_speed.py"}

# -----------------------------
# 📞 WebSocket handler
# -----------------------------
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for the Pipecat transport.
    """
    await websocket.accept()
    logger.info("Inbound WebSocket connection established.")

    call_sid: str = ""
    caller: str = ""

    current_call_data = _CURRENT_INBOUND_CALL.copy()
    if current_call_data:
        call_sid = current_call_data.get("call_sid", "")
        caller = current_call_data.get("caller", "")
        logger.info(f"[websocket] Fallback 1: Found call_sid={call_sid},"
                    f" caller={caller} from _CURRENT_INBOUND_CALL")

    if not call_sid:
        call_sid = f"inbound_call_{id(websocket)}"
        logger.info("[websocket] Fallback 2: Generated temporary "
                    f"call_sid={call_sid}, will wait in bot before lead scoring")

    logger.info(f"Inbound WebSocket connection accepted. Initial CallSid={call_sid},"
                f" Caller={caller}")

    websocket.scope["call_sid"] = call_sid
    websocket.scope["caller"] = caller
    logger.info("[websocket] Stored metadata in scope - scope['call_sid']="
                f"{websocket.scope.get('call_sid')}, scope['caller']="
                f"{websocket.scope.get('caller')}")

    try:
        args = WebSocketRunnerArguments(websocket=websocket)
        args.handle_sigint = False
        # Attach metadata so bot can see it
        args.call_sid = call_sid
        args.caller = caller

        # 2. CRITICAL CHANGE: Call the imported async function 'bot' directly with 'args'
        await bot(args) # <--- Replaced bot = create_bot() and await bot(args)

    except Exception as e:
        logger.exception(f"Inbound WS error: {e}")
        await websocket.close()

    logger.info(f"Inbound WebSocket connection closed for CallSid={call_sid}")


@app.api_route("/exotel-passthru", methods=["GET", "POST"])
async def exotel_passthru(request: Request):
    """exotel passthru API"""
    if request.method == "GET":
        params = dict(request.query_params)
        logger.info(f"[exotel-passthru] GET received: {params}")
        data = params
    else:
        form = await request.form()
        data = dict(form)
        logger.info(f"[exotel-passthru] POST received: {data}")

    call_sid = data.get("CallSid")
    if call_sid:
        # Store Exotel data and maybe trigger send
        await store_exotel(call_sid, data)

    return Response(content="OK", media_type="text/plain")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
