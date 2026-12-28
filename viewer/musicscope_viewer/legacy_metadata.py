"""Response-only translation for known legacy metadata values."""
import hashlib

# Exact legacy UTF-8 digests keep the compatibility table English and leave
# unknown imported text untouched. Callers apply it only to presentation fields.
_TEXT_BY_SHA256 = {
    "6b49e2590447a098c48c4baf523affc5c4d23fd804d41d1ace8a0e2a273f3178": "All automatic events are unverified predictions. Model scores are not probability-calibrated and must not be treated directly as ground truth.",
    "9f6ce3d96e4938cbe98b8e7d91353caea706df3b8560b4542d1d4e92531fe3a7": "Vocal and melodic-instrument intervals are energy-based activity detections on separated stems and may include bleed; they are not lyrics, phrases, or note transcriptions.",
    "6381b8a8adde28ee11b0e591f387a00526ba41706c839679e8eceb75cc755663": "The drum model outputs only Kick / Snare / Hi-hat; open and closed hi-hats, Crash, Ride, and Toms are not yet classified automatically.",
    "fb82d73a5dc66cf587180dee9263acf32e69424d19c67fbac99385c588130bf3": "Drum-event duration is the model activation duration, not the actual decay length of the drum hit.",
    "a1a2ce1bc32f754f8ca125eac225cadf6406a8f875b2908d0c468abf0b63ba11": "BPM is based on the median interval between adjacent beats and may be ambiguous between half-time and double-time; listen to confirm.",
    "1d9c48047a2b2169eb1126d91e6e6be0625862d3834127e8989af7b5e0f8a3bd": "Could not determine a fixed time signature and complete bar grid. Listen and set it manually; automatically detected downbeats are retained.",
    "e02c9ddbf942336c5cca847f500eb32ea14519b0c7ea13c2331ddb25b7b3d4c2": "The four-stem model does not separate Guitar / Piano independently; they may be mixed into Other.",
    "90453ef53a3da284ce8fbb5af29a70268b6b5265a9aab7969d1e3785a8c75abf": "The six-stem Demucs model is experimental; Piano in particular may contain substantial bleed and artifacts.",
    "91d66eee58d234d6c692f9e71f595c991bdc812c698fdf17996d1b7b25556f58": "Current drum events use a spectral-rule baseline; instrument labels may be wrong, and confidence is a heuristic score.",
    "1bace1b5b426daffbcdccc37be4bf9cd51d78280836d1a545c016cd93c9ffffb": "Preparing analysis",
    "d6f766f2adf532274a487ddd31db43c01eb635ff966d6c3c41d62250ed094354": "Queued",
    "0ff9cc7e060ea234fe63695741be9358f50f125bfd06489c4f078e24c73bce77": "Analysis complete",
    "304b75c2c7f55425697289c4939495b551cc86c0d5968c2446e75040e49bc417": "Analysis failed",
    "cdd179dad43280c0302b2dc23f2c4ad8160d8369aff6d323cfb946bbf8afcd3d": "Task interrupted",
    "02d70331f50b7c69228164bb655ee505fa28e73cca869693e4c37c9723e87e80": "Analysis was interrupted by a service restart. Upload the same file again to retry.",
    "3efc6b8ca03f1dbe21892a04ace27bd28f9fc8dd26396c7de1a5e9400c6ff11d": "RuntimeError: CUDA was requested, but PyTorch cannot use the GPU. Select CPU or install a CUDA-enabled build of PyTorch.",
    "65cea266f6f36953b6af783e7c26dc87b23cdb91f8e5b9bbd879c3b9d69f49c6": "RuntimeError: The separator changed the audio length; analysis stopped to preserve the original timeline.",
    "add506f1b70a5e7d2bf70186441a83c01610b41b3d05354096e50aa193538251": "ValueError: Audio must be at least 1 second long.",
    "1a922f0f38b4b3eecab12e2db1e7a7a6f216b64b5498d491ee22b038ab99c4f4": "ValueError: The audio contains invalid values.",
}


def _translate_text(value):
    if not isinstance(value, str):
        return value
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
    return _TEXT_BY_SHA256.get(digest, value)


def _translate_values(value):
    if isinstance(value, str):
        return _translate_text(value)
    if isinstance(value, list):
        return [_translate_values(item) for item in value]
    if isinstance(value, dict):
        return {key: _translate_values(item) for key, item in value.items()}
    return value


def present_job(job):
    """Return an English response projection without modifying stored job data."""
    projected = dict(job)
    for field in ("stage", "error"):
        if field in projected:
            projected[field] = _translate_text(projected[field])
    return projected


def normalize_review_event(event):
    """Project review status for both legacy and current event records."""
    if not isinstance(event, dict):
        return event
    projected = dict(event)
    status = projected.get("review_status")
    if not isinstance(status, str) or status not in {"unreviewed", "accepted", "rejected"}:
        status = "accepted" if projected.get("verified") is True else "unreviewed"
    projected["review_status"] = status
    projected["verified"] = status == "accepted"
    return projected

def present_result(result):
    """Translate legacy metadata and normalize review state for response/export."""
    projected = dict(result)
    events = result.get("events")
    if isinstance(events, list):
        projected["events"] = [
            normalize_review_event(event) if isinstance(event, dict) else event
            for event in events
        ]
    warnings = result.get("warnings")
    if isinstance(warnings, list):
        projected["warnings"] = _translate_values(warnings)
    if "provenance" in result:
        projected["provenance"] = _translate_values(result["provenance"])
    tracks = result.get("tracks")
    if isinstance(tracks, list):
        projected["tracks"] = []
        for track in tracks:
            if isinstance(track, dict) and "method" in track:
                track = dict(track)
                track["method"] = _translate_text(track["method"])
            projected["tracks"].append(track)
    return projected
