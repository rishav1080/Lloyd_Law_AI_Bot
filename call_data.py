# call_data.py
import asyncio
from typing import Dict, Any
import httpx
from loguru import logger

API_URL = "https://lloydcollege.in/API/Agentic-AI/leadCapture.php"

# In-memory cache: { call_sid: { "lead": {...}, "exotel": {...} } }
_CALLS: Dict[str, Dict[str, Any]] = {}

# In-memory inbound mapping: stores call metadata from /inbound endpoint
# { call_sid: { "call_sid": "...", "caller": "..." } }
_INBOUND_CALLS: Dict[str, Dict[str, Any]] = {}

# Track the CURRENT/LATEST inbound call
_CURRENT_INBOUND_CALL: Dict[str, Any] = {}

# Event to signal when exotel data arrives for a specific call
# { call_sid: asyncio.Event() }
_EXOTEL_EVENTS: Dict[str, asyncio.Event] = {}


def _get_call(call_sid: str) -> Dict[str, Any]:
    return _CALLS.setdefault(call_sid, {})


async def _send_if_ready(call_sid: str):
    data = _CALLS.get(call_sid) or {}
    lead = data.get("lead")
    exotel = data.get("exotel")

    if not lead or not exotel:
        # Wait until we have both
        return

    # Merge both pieces into one payload
    payload = {
        # --- Lead fields from score_lead_from_transcript ---
        **lead,

        # --- Exotel call metadata ---
        "call_sid": call_sid,
        "call_from": exotel.get("CallFrom") or exotel.get("From"),
        "call_to": exotel.get("CallTo") or exotel.get("To"),
        "start_time": exotel.get("StartTime"),
        "end_time": exotel.get("EndTime"),
        "recording_url": exotel.get("Stream[RecordingUrl]"),
        "stream_status": exotel.get("Stream[Status]"),
        "stream_duration": exotel.get("Stream[Duration]"),
        "disconnected_by": exotel.get("Stream[DisconnectedBy]"),
    }

    # 🔥 Log full payload before sending
    try:
        logger.info(f"[leadCapture] Preparing to send for {call_sid}:")
        logger.info(payload)
    except Exception:
        logger.warning(f"[leadCapture] Failed to log payload for {call_sid}")

    # 🔥 Now perform the HTTP request
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(API_URL, json=payload)

            # Log status + body
            logger.info(f"[leadCapture] Response {resp.status_code} for {call_sid}: {resp.text}")

            resp.raise_for_status()

    except Exception as e:
        logger.exception(f"[leadCapture] Failed for {call_sid}: {e}")

    finally:
        # Remove stored data to free memory
        _CALLS.pop(call_sid, None)


async def store_lead(call_sid: str, lead: Dict[str, Any]):
    call = _get_call(call_sid)
    call["lead"] = lead
    await _send_if_ready(call_sid)


async def store_exotel(call_sid: str, exotel: Dict[str, Any]):
    # Sanitize and normalize Exotel payload before storing
    try:
        # If EndTime is missing or the epoch placeholder, try to compute it
        end_time = exotel.get("EndTime")
        invalid_end = (
            not end_time
            or str(end_time).strip() == ""
            or str(end_time).startswith("1970-01-01")
        )

        if invalid_end:
            start_time = exotel.get("StartTime") or exotel.get("Created") or exotel.get("start_time")
            duration_raw = exotel.get("Stream[Duration]") or exotel.get("Stream.Duration") or exotel.get("Duration") or exotel.get("stream_duration")
            duration_seconds = 0
            if duration_raw is not None:
                try:
                    duration_seconds = int(float(duration_raw))
                except Exception:
                    duration_seconds = 0

            if start_time and duration_seconds > 0:
                from datetime import datetime, timedelta

                # Try common datetime formats
                parsed = None
                for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d-%m-%Y %H:%M:%S", "%d-%m-%Y %H:%M"):
                    try:
                        parsed = datetime.strptime(start_time, fmt)
                        break
                    except Exception:
                        continue

                if parsed:
                    exotel["EndTime"] = (parsed + timedelta(seconds=duration_seconds)).strftime("%Y-%m-%d %H:%M:%S")
            elif exotel.get("CurrentTime"):
                # Fallback to CurrentTime when StartTime or Duration unavailable
                exotel["EndTime"] = exotel.get("CurrentTime")
    except Exception:
        logger.exception("[exotel] Failed to normalize EndTime")

    call = _get_call(call_sid)
    call["exotel"] = exotel

    # Signal ALL waiting events (in case any WebSocket is waiting with a temp ID)
    # This handles the case where WebSocket generated a temp ID and is waiting for real exotel data
    for event in _EXOTEL_EVENTS.values():
        event.set()

    await _send_if_ready(call_sid)


def get_exotel_data(call_sid: str) -> Dict[str, Any]:
    """Retrieve stored exotel data for a call_sid"""
    call = _CALLS.get(call_sid, {})
    return call.get("exotel", {})


def store_inbound_call(call_sid: str, caller: str):
    """Store call metadata from /inbound endpoint for later WebSocket retrieval"""
    _INBOUND_CALLS[call_sid] = {
        "call_sid": call_sid,
        "caller": caller,
    }
    # Always update CURRENT to latest inbound call
    _CURRENT_INBOUND_CALL.clear()
    _CURRENT_INBOUND_CALL.update({
        "call_sid": call_sid,
        "caller": caller,
    })


def get_inbound_call(call_sid: str) -> Dict[str, Any]:
    """Retrieve stored inbound call metadata by call_sid"""
    return _INBOUND_CALLS.get(call_sid, {})


async def wait_for_exotel_data(call_sid: str, timeout: float = 5.0) -> Dict[str, Any]:
    """
    Wait for exotel data to arrive for a specific call_sid.
    Returns the exotel data if it arrives within timeout, otherwise returns empty dict.
    """
    if call_sid in _CALLS and _CALLS[call_sid].get("exotel"):
        # Data already available
        return _CALLS[call_sid]["exotel"]
    
    # Create or get event for this call_sid
    if call_sid not in _EXOTEL_EVENTS:
        _EXOTEL_EVENTS[call_sid] = asyncio.Event()
    
    event = _EXOTEL_EVENTS[call_sid]
    
    try:
        # Wait for event to be set (with timeout)
        await asyncio.wait_for(event.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        # Timeout waiting for exotel data
        pass
    
    # Return whatever data we have now
    if call_sid in _CALLS:
        return _CALLS[call_sid].get("exotel", {})
    return {}
