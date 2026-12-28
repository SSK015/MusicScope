import copy
import csv
import io
import json
import sys
from types import ModuleType
import pytest
from fastapi.testclient import TestClient
from musicscope import app as api, store

JOB_ID = 'a'*32


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store,'DATA',tmp_path)
    monkeypatch.setattr(api,'DATA',tmp_path)
    folder = tmp_path/JOB_ID
    folder.mkdir()
    store.atomic_write(folder/'job.json',dict(id=JOB_ID,status='complete',created_at='2026-01-01',filename='test.wav'))
    value = dict(id=JOB_ID,duration=4,revision=0,beats=[0,.5,1,1.5,2,2.5,3,3.5],downbeats=[],
                 time_signature=None,grid={'beats_per_bar':None,'first_downbeat_index':None,'source':'unknown'},
                 events=[dict(id='hit',timestamp=.5,duration=.05,instrument='drums',event_type='kick',
                              confidence=.8,confidence_kind='model',source='model',verified=False,original=None,
                              method='test-model',beat_position=None)])
    store.atomic_write(folder/'result.json',value)
    store.atomic_write(folder/'predictions.json',value)
    with TestClient(api.app) as client:
        yield client,folder


def test_edit_conflict_and_immutable_prediction(client):
    c,folder=client
    result = c.patch(f'/api/jobs/{JOB_ID}/events/hit',json={'revision':0,'timestamp':.75,'event_type':'snare'}).json()
    e=result['events'][0]
    assert result['revision']==1 and e['timestamp']==.75 and e['source']=='human'
    assert e['original']['timestamp']==.5 and e['original']['confidence']==.8
    assert e['confidence'] is None and not e['verified']
    assert e['review_status']=='unreviewed'
    assert c.patch(f'/api/jobs/{JOB_ID}/events/hit',json={'revision':0,'verified':True}).status_code==409
    assert store.read(folder/'predictions.json')['events'][0]['event_type']=='kick'
    assert len(list((folder/'history').glob('*.json')))==1


def test_bounds_validation_and_instrument_classes(client):
    c,_=client
    path=f'/api/jobs/{JOB_ID}/events/hit'
    for changes in [{'timestamp':4},{'duration':4},{'event_type':'activity'},{'timestamp':None},
                    {'beat_position':{'bar':1,'beat':1,'subdivision':1}}]:
        assert c.patch(path,json={'revision':0,**changes}).status_code==422
    assert c.get(f'/api/jobs/{JOB_ID}/result').json()['revision']==0


def test_overlap_create_export_and_delete(client):
    c,_=client
    res=c.post(f'/api/jobs/{JOB_ID}/events',json=dict(revision=0,timestamp=.5,duration=.5,instrument='vocals',event_type='activity'))
    assert res.status_code==200
    value=res.json()
    assert len(value['events'])==2 and value['events'][0]['timestamp']==value['events'][1]['timestamp']
    assert next(e for e in value['events'] if e['instrument']=='vocals')['review_status']=='unreviewed'
    export=c.get(f'/api/jobs/{JOB_ID}/export?format=csv')
    assert export.status_code==200 and 'original_timestamp' in export.text and 'review_status' in export.text and 'vocals' in export.text
    new=next(e for e in value['events'] if e['instrument']=='vocals')
    assert c.delete(f"/api/jobs/{JOB_ID}/events/{new['id']}?revision=1").json()['revision']==2


def test_grid_mapping_and_verification_invalidation(client):
    c,_=client
    c.patch(f'/api/jobs/{JOB_ID}/events/hit',json={'revision':0,'verified':True})
    res=c.put(f'/api/jobs/{JOB_ID}/grid',json={'revision':1,'beats_per_bar':4,'first_downbeat_index':0}).json()
    assert res['time_signature']=='4/4' and res['grid']['source']=='human'
    assert res['events'][0]['beat_position']=={'bar':1,'beat':2,'subdivision':0.0}
    assert res['events'][0]['verified'] is False
    assert res['events'][0]['review_status']=='unreviewed'


def test_cross_site_upload_is_denied(client):
    c,_=client
    assert c.post('/api/jobs',headers={'origin':'https://untrusted.example'},files={'file':('test.wav',b'bad','audio/wav')}).status_code==403


def test_interrupted_edit_recovers_from_journal(client):
    c,folder=client
    before=store.read(folder/'result.json')
    after=copy.deepcopy(before)
    after['revision']=1
    after['events'][0]['verified']=True
    store.atomic_write(folder/'pending-edit.json',dict(revision=1,before=before,after=after,action='verify'))
    recovered=c.get(f'/api/jobs/{JOB_ID}/result').json()
    assert recovered['revision']==1 and recovered['events'][0]['verified']
    assert (folder/'history'/'000001.json').exists()
    assert not (folder/'pending-edit.json').exists()


def test_audio_range_requests_for_browser_playback(client):
    c,folder=client
    import numpy as np
    import soundfile as sf
    sf.write(folder/'original.wav',np.zeros((44100,2)),44100)
    response=c.get(f'/api/jobs/{JOB_ID}/audio/original',headers={'range':'bytes=0-127'})
    assert response.status_code==206 and len(response.content)==128
    assert response.headers['content-range'].startswith('bytes 0-127/')


def test_upload_dedup_keeps_edits_and_retries_failed(client,monkeypatch):
    c,_=client
    submitted=[]
    monkeypatch.setattr(api.executor,'submit',lambda fn,job:submitted.append(job))
    kwargs=dict(files={'file':('song.wav',b'not-real-audio','audio/wav')},data={'drum_backend':'cnn'})
    first=c.post('/api/jobs',**kwargs).json()
    second=c.post('/api/jobs',**kwargs).json()
    assert first['id']==second['id'] and second['cached'] is True and len(submitted)==1
    store.update_job(first['id'],status='failed')
    retry=c.post('/api/jobs',**kwargs)
    assert retry.status_code==202 and len(submitted)==2
    assert not list(api.DATA.glob('upload-*'))


COMPAT_LEGACY_WARNINGS = [
    "\u6240\u6709\u81ea\u52a8\u4e8b\u4ef6\u5747\u4e3a\u672a\u9a8c\u8bc1\u9884\u6d4b\uff1b\u6a21\u578b\u5206\u6570\u672a\u7ecf\u6982\u7387\u6821\u51c6\uff0c\u4e0d\u80fd\u76f4\u63a5\u4f5c\u4e3a Ground Truth\u3002",
    "\u4eba\u58f0\u4e0e\u65cb\u5f8b\u4e50\u5668\u533a\u95f4\u662f\u5206\u79bb\u97f3\u8f68\u7684\u80fd\u91cf\u6d3b\u52a8\u68c0\u6d4b\uff0c\u53ef\u80fd\u542b\u4e32\u97f3\uff1b\u4e0d\u662f\u6b4c\u8bcd\u3001\u4e50\u53e5\u6216\u97f3\u7b26\u8f6c\u5f55\u3002",
    "\u9f13\u6a21\u578b\u53ea\u8f93\u51fa Kick / Snare / Hi-hat\uff1b\u5f00\u95ed\u9572\u3001Crash\u3001Ride\u3001Toms \u5c1a\u672a\u81ea\u52a8\u5206\u7c7b\u3002",
    "\u9f13\u4e8b\u4ef6 duration \u8868\u793a\u6a21\u578b\u6fc0\u6d3b\u6301\u7eed\u65f6\u95f4\uff0c\u4e0d\u662f\u9f13\u4ef6\u5b9e\u9645\u4f59\u97f3\u957f\u5ea6\u3002",
    "BPM \u53d6\u76f8\u90bb\u62cd\u70b9\u95f4\u9694\u7684\u4e2d\u4f4d\u6570\uff0c\u53ef\u80fd\u6709\u534a\u901f/\u500d\u901f\u6b67\u4e49\uff1b\u9700\u8bd5\u542c\u786e\u8ba4\u3002",
    "\u65e0\u6cd5\u786e\u5b9a\u56fa\u5b9a\u62cd\u53f7\u4e0e\u5b8c\u6574\u5c0f\u8282\u7f51\u683c\uff1b\u8bf7\u8bd5\u542c\u540e\u624b\u52a8\u8bbe\u7f6e\uff0c\u81ea\u52a8\u5f3a\u62cd\u4ecd\u4fdd\u7559\u3002",
    "\u56db\u8f68\u6a21\u578b\u672a\u72ec\u7acb\u5206\u79bb Guitar / Piano\uff1b\u4e24\u8005\u53ef\u80fd\u6df7\u5728 Other \u4e2d\u3002",
    "\u516d\u8f68 Demucs \u4e3a\u5b9e\u9a8c\u6a21\u578b\uff0c\u5c24\u5176 Piano \u53ef\u80fd\u6709\u4e25\u91cd\u4e32\u97f3\u548c\u4f2a\u5f71\u3002",
    "\u5f53\u524d\u9f13\u70b9\u4f7f\u7528\u9891\u8c31\u89c4\u5219\u57fa\u7ebf\uff1b\u9f13\u4ef6\u6807\u7b7e\u53ef\u80fd\u9519\u8bef\uff0cconfidence \u4e3a\u542f\u53d1\u5f0f\u5206\u6570\u3002",
]
COMPAT_ENGLISH_WARNINGS = [
    "All automatic events are unverified predictions. Model scores are not probability-calibrated and must not be treated directly as ground truth.",
    "Vocal and melodic-instrument intervals are energy-based activity detections on separated stems and may include bleed; they are not lyrics, phrases, or note transcriptions.",
    "The drum model outputs only Kick / Snare / Hi-hat; open and closed hi-hats, Crash, Ride, and Toms are not yet classified automatically.",
    "Drum-event duration is the model activation duration, not the actual decay length of the drum hit.",
    "BPM is based on the median interval between adjacent beats and may be ambiguous between half-time and double-time; listen to confirm.",
    "Could not determine a fixed time signature and complete bar grid. Listen and set it manually; automatically detected downbeats are retained.",
    "The four-stem model does not separate Guitar / Piano independently; they may be mixed into Other.",
    "The six-stem Demucs model is experimental; Piano in particular may contain substantial bleed and artifacts.",
    "Current drum events use a spectral-rule baseline; instrument labels may be wrong, and confidence is a heuristic score.",
]
COMPAT_LEGACY_STAGES = [
    ("\u51c6\u5907\u5206\u6790", "Preparing analysis"),
    ("\u6392\u961f\u4e2d", "Queued"),
    ("\u5206\u6790\u5b8c\u6210", "Analysis complete"),
    ("\u5206\u6790\u5931\u8d25", "Analysis failed"),
    ("\u4efb\u52a1\u88ab\u4e2d\u65ad", "Task interrupted"),
]
COMPAT_LEGACY_JOB_ERROR = "\u670d\u52a1\u91cd\u542f\u4e2d\u65ad\u4e86\u5206\u6790\uff1b\u91cd\u65b0\u4e0a\u4f20\u76f8\u540c\u6587\u4ef6\u53ef\u91cd\u8bd5\u3002"


def test_legacy_metadata_is_translated_only_in_api_responses(client):
    c, folder = client
    job = store.read(folder / "job.json")
    job["error"] = COMPAT_LEGACY_JOB_ERROR
    for old_stage, english_stage in COMPAT_LEGACY_STAGES:
        job["stage"] = old_stage
        store.atomic_write(folder / "job.json", job)
        assert c.get(f"/api/jobs/{JOB_ID}").json()["stage"] == english_stage
        assert c.get("/api/jobs").json()[0]["stage"] == english_stage
    job["stage"] = COMPAT_LEGACY_STAGES[2][0]
    store.atomic_write(folder / "job.json", job)

    value = store.read(folder / "result.json")
    value["filename"] = COMPAT_LEGACY_STAGES[2][0]
    value["warnings"] = list(COMPAT_LEGACY_WARNINGS)
    value["provenance"] = {"legacy_note": COMPAT_LEGACY_WARNINGS[1]}
    value["tracks"] = [{"instrument": "vocals", "method": COMPAT_LEGACY_WARNINGS[2]}]
    value["events"][0].update(
        method=COMPAT_LEGACY_WARNINGS[3],
        source=COMPAT_LEGACY_WARNINGS[4],
        original={"timestamp": 0.5, "legacy_note": COMPAT_LEGACY_WARNINGS[5]},
    )
    store.atomic_write(folder / "result.json", value)
    store.atomic_write(folder / "predictions.json", value)
    job_before = (folder / "job.json").read_bytes()
    result_before = (folder / "result.json").read_bytes()
    predictions_before = (folder / "predictions.json").read_bytes()

    response = c.get(f"/api/jobs/{JOB_ID}/result")
    assert response.status_code == 200
    projected = response.json()
    assert projected["warnings"] == COMPAT_ENGLISH_WARNINGS
    assert projected["provenance"]["legacy_note"] == COMPAT_ENGLISH_WARNINGS[1]
    assert projected["tracks"][0]["method"] == COMPAT_ENGLISH_WARNINGS[2]
    assert projected["filename"] == COMPAT_LEGACY_STAGES[2][0]
    assert projected["events"][0]["method"] == COMPAT_LEGACY_WARNINGS[3]
    assert projected["events"][0]["source"] == COMPAT_LEGACY_WARNINGS[4]
    assert projected["events"][0]["original"]["legacy_note"] == COMPAT_LEGACY_WARNINGS[5]
    assert projected["revision"] == 0
    assert projected["grid"] == value["grid"]
    assert (folder / "job.json").read_bytes() == job_before
    assert (folder / "result.json").read_bytes() == result_before
    assert (folder / "predictions.json").read_bytes() == predictions_before

    exported = c.get(f"/api/jobs/{JOB_ID}/export?format=json")
    assert exported.status_code == 200
    assert exported.json()["warnings"] == COMPAT_ENGLISH_WARNINGS
    edited = c.patch(
        f"/api/jobs/{JOB_ID}/events/hit",
        json={"revision": 0, "verified": True},
    )
    assert edited.status_code == 200
    edited_value = edited.json()
    assert edited_value["revision"] == 1
    assert edited_value["warnings"] == COMPAT_ENGLISH_WARNINGS
    assert edited_value["events"][0]["method"] == COMPAT_LEGACY_WARNINGS[3]
    assert edited_value["events"][0]["original"]["legacy_note"] == COMPAT_LEGACY_WARNINGS[5]
    stored = store.read(folder / "result.json")
    assert stored["warnings"] == COMPAT_LEGACY_WARNINGS
    assert stored["events"][0]["original"]["legacy_note"] == COMPAT_LEGACY_WARNINGS[5]
    assert (folder / "predictions.json").read_bytes() == predictions_before

def test_new_analysis_events_persist_unreviewed_status(client, monkeypatch):
    _, folder = client
    result = store.read(folder / "result.json")
    result["events"][0].pop("review_status", None)
    fake_pipeline = ModuleType("musicscope.pipeline")
    fake_pipeline.analyze = lambda job, output_dir, progress: result
    monkeypatch.setitem(sys.modules, "musicscope.pipeline", fake_pipeline)

    api.run_job(store.read(folder / "job.json"))

    stored = store.read(folder / "result.json")
    predicted = store.read(folder / "predictions.json")
    assert stored["events"][0]["review_status"] == "unreviewed"
    assert stored["events"][0]["verified"] is False
    assert predicted["events"][0]["review_status"] == "unreviewed"


def test_legacy_review_status_projects_from_verified_to_response_and_exports(client):
    c, folder = client
    value = store.read(folder / "result.json")
    value["events"][0]["verified"] = True
    value["events"][0].pop("review_status", None)
    store.atomic_write(folder / "result.json", value)
    before = (folder / "result.json").read_bytes()

    response = c.get(f"/api/jobs/{JOB_ID}/result")
    assert response.json()["events"][0]["review_status"] == "accepted"
    assert response.json()["events"][0]["verified"] is True
    assert store.read(folder / "result.json")["events"][0].get("review_status") is None
    assert (folder / "result.json").read_bytes() == before
    assert c.get(f"/api/jobs/{JOB_ID}/export?format=json").json()["events"][0]["review_status"] == "accepted"

    exported = c.get(f"/api/jobs/{JOB_ID}/export?format=csv")
    rows = list(csv.DictReader(io.StringIO(exported.content.decode("utf-8-sig"))))
    assert rows[0]["review_status"] == "accepted"
    assert rows[0]["verified"] == "True"


def test_event_patch_review_decision_keeps_score_and_rejects_conflicts(client):
    c, folder = client
    path = f"/api/jobs/{JOB_ID}/events/hit"
    conflict = c.patch(path, json={"revision": 0, "verified": True, "review_status": "rejected"})
    assert conflict.status_code == 422
    assert c.get(f"/api/jobs/{JOB_ID}/result").json()["revision"] == 0

    response = c.patch(path, json={"revision": 0, "review_status": "accepted"})
    event = response.json()["events"][0]
    assert response.status_code == 200
    assert event["review_status"] == "accepted" and event["verified"] is True
    assert event["confidence"] == .8 and event["event_type"] == "kick"
    assert event["original"]["confidence"] == .8 and event["source"] == "human"
    assert store.read(folder / "result.json")["events"][0]["review_status"] == "accepted"

    compatibility = c.patch(path, json={"revision": 1, "verified": False})
    compat_event = compatibility.json()["events"][0]
    assert compatibility.status_code == 200
    assert compat_event["review_status"] == "unreviewed" and compat_event["verified"] is False
    assert compat_event["confidence"] == .8


def test_patch_rejected_matches_verified_false_and_conflicts_are_rejected(client):
    c, _ = client
    path = f"/api/jobs/{JOB_ID}/events/hit"
    accepted_conflict = c.patch(path, json={
        "revision": 0, "review_status": "accepted", "verified": False,
    })
    rejected_conflict = c.patch(path, json={
        "revision": 0, "review_status": "rejected", "verified": True,
    })
    assert accepted_conflict.status_code == 422
    assert rejected_conflict.status_code == 422

    compatible = c.patch(path, json={
        "revision": 0, "review_status": "rejected", "verified": False,
    })
    event = compatible.json()["events"][0]
    assert compatible.status_code == 200
    assert event["review_status"] == "rejected" and event["verified"] is False
    assert event["confidence"] == .8
    assert c.get(f"/api/jobs/{JOB_ID}/result").json()["revision"] == 1


@pytest.mark.parametrize("decision,status,verified", [
    ("accept", "accepted", True),
    ("reject", "rejected", False),
    ("reset", "unreviewed", False),
])
def test_bulk_review_decisions_persist_and_export(client, decision, status, verified):
    c, folder = client
    event_id = "b" * 32
    value = store.read(folder / "result.json")
    value["events"][0]["id"] = event_id
    store.atomic_write(folder / "result.json", value)
    before_predictions = (folder / "predictions.json").read_bytes()

    response = c.post(f"/api/jobs/{JOB_ID}/review", json={
        "revision": 0, "decision": decision, "event_ids": [event_id],
    })
    assert response.status_code == 200
    result = response.json()
    event = result["events"][0]
    assert result["revision"] == 1
    assert event["review_status"] == status and event["verified"] is verified
    assert event["confidence"] == .8 and event["event_type"] == "kick"
    assert event["original"]["event_type"] == "kick" and event["source"] == "human"
    assert store.read(folder / "result.json")["events"][0]["review_status"] == status
    assert (folder / "predictions.json").read_bytes() == before_predictions
    assert c.get(f"/api/jobs/{JOB_ID}/export?format=json").json()["events"][0]["review_status"] == status
    rows = list(csv.DictReader(io.StringIO(c.get(f"/api/jobs/{JOB_ID}/export?format=csv").content.decode("utf-8-sig"))))
    assert rows[0]["review_status"] == status


def test_reset_keeps_current_score_eligible_for_threshold_review(client):
    c, folder = client
    event_id = "b" * 32
    value = store.read(folder / "result.json")
    value["events"][0]["id"] = event_id
    store.atomic_write(folder / "result.json", value)

    accepted = c.post(f"/api/jobs/{JOB_ID}/review", json={
        "revision": 0, "decision": "accept", "event_ids": [event_id],
    })
    reset = c.post(f"/api/jobs/{JOB_ID}/review", json={
        "revision": 1, "decision": "reset", "event_ids": [event_id],
    })
    event = reset.json()["events"][0]
    assert accepted.status_code == 200 and reset.status_code == 200
    assert event["review_status"] == "unreviewed" and event["source"] == "human"
    assert event["confidence"] == .8

    threshold = c.post(f"/api/jobs/{JOB_ID}/review", json={
        "revision": 2, "decision": "accept", "minimum_confidence": .8,
    })
    reviewed = threshold.json()["events"][0]
    assert threshold.status_code == 200
    assert threshold.json()["revision"] == 3
    assert reviewed["review_status"] == "accepted" and reviewed["confidence"] == .8
    assert len(list((folder / "history").glob("*.json"))) == 3


def test_confidence_review_selects_only_unreviewed_finite_current_scores(client):
    c, folder = client
    value = store.read(folder / "result.json")
    base = value["events"][0]
    value["events"] = [
        dict(base, id="hit", confidence=.8, verified=False, review_status="unreviewed", source="human"),
        dict(base, id="low", confidence=.4, verified=False, review_status="unreviewed"),
        dict(base, id="edited", confidence=None, verified=False, review_status="unreviewed",
             original=dict(base, confidence=.99)),
        dict(base, id="notfinite", confidence="inf", verified=False, review_status="unreviewed"),
        dict(base, id="outofrange", confidence=1.1, verified=False, review_status="unreviewed"),
        dict(base, id="rejected", confidence=.99, verified=False, review_status="rejected"),
        dict(base, id="accepted", confidence=.99, verified=True, review_status="accepted"),
        dict(base, id="vocal", instrument="vocals", confidence=.99, verified=False, review_status="unreviewed"),
    ]
    store.atomic_write(folder / "result.json", value)

    response = c.post(f"/api/jobs/{JOB_ID}/review", json={
        "revision": 0, "decision": "accept", "minimum_confidence": .75, "instruments": ["drums"],
    })
    assert response.status_code == 200
    result = response.json()
    statuses = {event["id"]: event["review_status"] for event in result["events"]}
    assert statuses == {
        "hit": "accepted",
        "low": "unreviewed",
        "edited": "unreviewed",
        "notfinite": "unreviewed",
        "outofrange": "unreviewed",
        "rejected": "rejected",
        "accepted": "accepted",
        "vocal": "unreviewed",
    }
    assert result["revision"] == 1
    hit = next(event for event in result["events"] if event["id"] == "hit")
    assert hit["confidence"] == .8


@pytest.mark.parametrize("payload,expected", [
    ({"decision": "accept", "event_ids": []}, 422),
    ({"decision": "accept", "event_ids": ["bad"]}, 422),
    ({"decision": "accept", "event_ids": ["a" * 32, "a" * 32]}, 422),
    ({"decision": "accept", "event_ids": ["a" * 32], "minimum_confidence": .5}, 422),
    ({"decision": "reject", "minimum_confidence": .5}, 422),
    ({"decision": "accept", "minimum_confidence": True}, 422),
    ({"decision": "reset", "minimum_confidence": .5}, 422),
    ({"decision": "accept", "event_ids": ["a" * 32], "instruments": ["drums"]}, 422),
    ({"decision": "accept", "event_ids": ["b" * 32]}, 404),
    ({"decision": "accept", "event_ids": ["a" * 32] * 2001}, 422),
])
def test_review_invalid_selectors_and_missing_ids_do_not_mutate(client, payload, expected):
    c, folder = client
    response = c.post(f"/api/jobs/{JOB_ID}/review", json={"revision": 0, **payload})
    assert response.status_code == expected
    assert c.get(f"/api/jobs/{JOB_ID}/result").json()["revision"] == 0
    assert store.read(folder / "result.json")["events"][0].get("review_status") is None
    assert not (folder / "history").exists()


def test_review_stale_revision_conflicts_without_second_mutation(client):
    c, folder = client
    event_id = "b" * 32
    value = store.read(folder / "result.json")
    value["events"][0]["id"] = event_id
    store.atomic_write(folder / "result.json", value)
    first = c.post(f"/api/jobs/{JOB_ID}/review", json={
        "revision": 0, "decision": "reject", "event_ids": [event_id],
    })
    stale = c.post(f"/api/jobs/{JOB_ID}/review", json={
        "revision": 0, "decision": "accept", "event_ids": [event_id],
    })
    assert first.status_code == 200 and stale.status_code == 409
    assert c.get(f"/api/jobs/{JOB_ID}/result").json()["events"][0]["review_status"] == "rejected"
    assert len(list((folder / "history").glob("*.json"))) == 1


@pytest.mark.parametrize("status", ["accepted", "rejected"])
def test_content_edit_resets_prior_decision_and_invalidates_current_score(client, status):
    c, _ = client
    path = f"/api/jobs/{JOB_ID}/events/hit"
    decided = c.patch(path, json={"revision": 0, "review_status": status})
    assert decided.status_code == 200
    edited = c.patch(path, json={"revision": 1, "timestamp": .75})
    event = edited.json()["events"][0]
    assert edited.status_code == 200
    assert event["review_status"] == "unreviewed" and event["verified"] is False
    assert event["confidence"] is None and event["original"]["confidence"] == .8
    assert event["original"].get("review_status") is None


def test_content_edit_can_set_explicit_decision(client):
    c, _ = client
    response = c.patch(
        f"/api/jobs/{JOB_ID}/events/hit",
        json={"revision": 0, "timestamp": .75, "review_status": "rejected"},
    )
    event = response.json()["events"][0]
    assert response.status_code == 200
    assert event["review_status"] == "rejected" and event["verified"] is False
    assert event["confidence"] is None and event["original"]["confidence"] == .8
