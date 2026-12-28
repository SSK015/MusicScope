import subprocess
import imageio_ffmpeg
import numpy as np
import pytest
import soundfile as sf
from musicscope.audio import decode


@pytest.mark.parametrize('extension,codec',[('wav','pcm_s16le'),('mp3','libmp3lame'),('flac','flac')])
def test_real_decode_supported_formats_on_original_timeline(tmp_path,extension,codec):
    sr=22050
    time=np.arange(sr*2)/sr
    y=.1*np.sin(2*np.pi*440*time)
    original=tmp_path/'test-source.wav'
    encoded=tmp_path/f'encoded.{extension}'
    output=tmp_path/'decoded.wav'
    sf.write(original,y,sr)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-threads','1','-y','-i',str(original),
                    '-c:a',codec,str(encoded)],check=True,capture_output=True,
                   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    # Uploaded inputs deliberately have no extension; decoder probes the content.
    uploaded=tmp_path/'input'
    encoded.rename(uploaded)
    decoded,rate=decode(uploaded,output)
    assert rate==44100 and decoded.shape[1]==2
    assert abs(len(decoded)/rate-2)<.01
    assert np.max(abs(decoded))>.05


def test_invalid_audio_fails_without_result(tmp_path):
    source=tmp_path/'input'
    source.write_text('not audio')
    with pytest.raises(ValueError,match='Could not decode'):
        decode(source,tmp_path/'original.wav')
