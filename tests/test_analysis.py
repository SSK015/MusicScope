import numpy as np
from musicscope.analysis import activity_intervals, beat_position, infer_grid, spectral_drums
from musicscope.audio import peaks


def test_beat_mapping_preserves_eighth_notes_and_pickup():
    beats = np.arange(.2,5,.5).tolist()
    grid = {'beats_per_bar':4,'first_downbeat_index':1,'source':'human'}
    assert beat_position(.1,beats,grid) is None
    assert beat_position(.45,beats,grid)=={'bar':None,'beat':None,'subdivision':.5}
    assert beat_position(.95,beats,grid)=={'bar':1,'beat':1,'subdivision':.5}
    assert beat_position(2.7,beats,grid)=={'bar':2,'beat':1,'subdivision':0.0}
    assert beat_position(10,beats,grid) is None
    assert beat_position(.7-1e-9,beats,grid)['subdivision'] < 1


def test_meter_requires_consistent_downbeats_and_evidence():
    beats = np.arange(0,10,.5).tolist()
    grid,signature = infer_grid(beats,[0,2,4,6])
    assert signature=='4/4' and grid['source']=='model'
    assert infer_grid(beats,[0,2,4])[1] is None
    assert infer_grid(beats,[0,2,4,6.5])[1] is None
    assert infer_grid(beats,[.2,2.2,4.2,6.2])[1] is None
    assert infer_grid(beats,[0,1.5,3,4.5])[1]=='3/4'


def test_activity_silence_and_two_phrases_have_original_timing():
    sr = 1000
    y = np.zeros(sr*4,dtype=np.float32)
    assert activity_intervals(y,sr)==[]
    y[1000:1600] = .3
    y[2500:3200] = .2
    assert np.allclose(activity_intervals(y,sr),[(1,.6),(2.5,.7)])
    y[1700:1900] = .2  # merge <180 ms breath gap into activity phrase
    assert np.allclose(activity_intervals(y,sr),[(1,.9),(2.5,.7)])


def test_no_percussion_on_silence_and_last_waveform_sample_not_lost():
    assert spectral_drums(np.zeros(22050,dtype=np.float32),22050)==[]
    y = np.zeros(1001)
    y[-1] = 1
    assert peaks(y,count=10)[-1]==1
