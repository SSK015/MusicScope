"""Create a compact hosted playback bundle from a completed local analysis."""
import argparse, hashlib, json, shutil, subprocess, tarfile
from pathlib import Path
import soundfile as sf
import imageio_ffmpeg

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while b:=f.read(1048576): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('job',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    job=a.job.resolve(strict=True)
    result=json.loads((job/'result.json').read_text(encoding='utf-8'))
    if result['id']!=job.name: raise ValueError('Unexpected job ID')
    out=a.output.resolve()/job.name
    if out.exists(): raise FileExistsError('Output already exists; use a fresh export directory')
    out.mkdir(parents=True)
    records={}
    names=['original']+[t['instrument'] for t in result['tracks'] if t['available']]
    for name in names:
        src=job/(name+'.wav')
        dest=out/(name+'.mp3')
        original=sf.info(src)
        if name=='original' and sf.info(job/'input').format=='MP3':
            shutil.copyfile(job/'input',dest)
        else:
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-nostdin','-y','-threads','2','-i',str(src),'-map_metadata','-1','-c:a','libmp3lame','-b:a','192k','-write_xing','1',str(dest)],check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        encoded=sf.info(dest)
        if encoded.frames!=original.frames or encoded.samplerate!=original.samplerate:
            raise RuntimeError('Preview changed decoded length: '+name)
        records[name]=dict(file=dest.name,bytes=dest.stat().st_size,sha256=digest(dest),decoded_frames=encoded.frames,sample_rate=encoded.samplerate)
        print(name,records[name]['bytes'],flush=True)
    result['provenance']['hosted_audio']={'purpose':'compressed audition copies; original inference used WAV locally','stem_codec':'MP3 192 kbps','assets':records}
    (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    shutil.copyfile(job/'job.json',out/'job.json')
    manifest={'schema':1,'id':result['id'],'input_sha256':result['provenance']['input_sha256'],'files':{p.name:{'bytes':p.stat().st_size,'sha256':digest(p)} for p in out.iterdir() if p.is_file()}}
    (out/'bundle.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    archive=out.with_suffix('.tar.gz')
    with tarfile.open(archive,'w:gz') as t: t.add(out,arcname=out.name)
    print(json.dumps({'archive':str(archive),'data_bytes':sum(p.stat().st_size for p in out.iterdir()),'archive_bytes':archive.stat().st_size,'id':result['id']}),flush=True)

if __name__=='__main__': main()
