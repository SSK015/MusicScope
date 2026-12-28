"""Run a complete Windows process tree inside verified Job Object limits.

No compiler/bootstrap dependency: uses only Python's standard library.
Fails closed on non-Windows or when the host cannot enforce these limits.
"""
import argparse
import ctypes as c
from ctypes import wintypes as w
import datetime
import json
import os
from pathlib import Path
import socket
import subprocess
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--memory-mb', type=int, default=4096)
    p.add_argument('--cpu-percent', type=int, default=25)
    p.add_argument('--parallelism', type=int, default=2)
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    if sys.platform != 'win32' or not command:
        p.error('Windows Job Objects required; supply -- executable arguments')
    if not 1 <= a.cpu_percent <= 100 or a.memory_mb < 256 or a.parallelism < 1:
        p.error('Invalid resource limits')
    k = c.WinDLL('kernel32', use_last_error=True)
    class Basic(c.Structure):
        _fields_ = [('ProcessTime', c.c_int64), ('JobTime', c.c_int64), ('Flags', w.DWORD),
                    ('MinWorking', c.c_size_t), ('MaxWorking', c.c_size_t),
                    ('ActiveProcesses', w.DWORD), ('Affinity', c.c_size_t),
                    ('Priority', w.DWORD), ('Scheduling', w.DWORD)]
    class IO(c.Structure):
        _fields_ = [(name, c.c_uint64) for name in ('ReadOps','WriteOps','OtherOps','ReadBytes','WriteBytes','OtherBytes')]
    class Extended(c.Structure):
        _fields_ = [('Basic', Basic), ('IO', IO), ('ProcessMemory', c.c_size_t),
                    ('JobMemory', c.c_size_t), ('PeakProcess', c.c_size_t), ('PeakJob', c.c_size_t)]
    class CPU(c.Structure):
        _fields_ = [('Flags', w.DWORD), ('Rate', w.DWORD)]
    k.CreateJobObjectW.argtypes = [c.c_void_p, w.LPCWSTR]
    k.CreateJobObjectW.restype = w.HANDLE
    for name in ('SetInformationJobObject', 'QueryInformationJobObject'):
        getattr(k, name).argtypes = [w.HANDLE, c.c_int, c.c_void_p, w.DWORD] + ([c.c_void_p] if name.startswith('Query') else [])
        getattr(k, name).restype = w.BOOL
    k.AssignProcessToJobObject.argtypes = [w.HANDLE,w.HANDLE]
    k.IsProcessInJob.argtypes = [w.HANDLE,w.HANDLE,c.POINTER(w.BOOL)]
    k.CloseHandle.argtypes = [w.HANDLE]
    def check(ok):
        if not ok:
            raise c.WinError(c.get_last_error())
    job = k.CreateJobObjectW(None,None)
    check(job)
    child = None
    try:
        ex = Extended()
        ex.Basic.Flags = 0x2000 | 0x200  # KILL_ON_JOB_CLOSE | JOB_MEMORY
        ex.JobMemory = a.memory_mb * 1024 * 1024
        cpu = CPU(1 | 4, a.cpu_percent * 100)  # ENABLE | HARD_CAP
        check(k.SetInformationJobObject(job,9,c.byref(ex),c.sizeof(ex)))
        check(k.SetInformationJobObject(job,15,c.byref(cpu),c.sizeof(cpu)))
        actual_ex, actual_cpu = Extended(), CPU()
        check(k.QueryInformationJobObject(job,9,c.byref(actual_ex),c.sizeof(ex),None))
        check(k.QueryInformationJobObject(job,15,c.byref(actual_cpu),c.sizeof(cpu),None))
        assert actual_ex.JobMemory == ex.JobMemory and actual_cpu.Rate == cpu.Rate
        assert actual_ex.Basic.Flags & 0x200 and actual_cpu.Flags & 4
        env = os.environ.copy()
        for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','MAX_JOBS','CMAKE_BUILD_PARALLEL_LEVEL','UV_CONCURRENT_BUILDS'):
            env[key] = str(a.parallelism)
        env['MUSICSCOPE_THREADS'] = str(a.parallelism)
        env['MUSICSCOPE_LIMITED'] = '1'
        env['PYTHONUNBUFFERED'] = '1'
        env['PYTHONUTF8'] = '1'
        child = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 creationflags=0x4 | 0x08000000)  # SUSPENDED | NO_WINDOW
        check(k.AssignProcessToJobObject(job,int(child._handle)))
        contained = w.BOOL()
        check(k.IsProcessInJob(int(child._handle),job,c.byref(contained)))
        assert contained.value
        record = dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),host=socket.gethostname(),
                      cpu_percent=a.cpu_percent,memory_mb=a.memory_mb,parallelism=a.parallelism,
                      contained=True,pid=child.pid,command=command,swap_control='not separately supported by Windows Job Objects')
        root = Path(__file__).resolve().parents[1]
        (root/'logs').mkdir(exist_ok=True)
        with (root/'logs'/'resource-limits.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
        nt = c.WinDLL('ntdll')
        nt.NtResumeProcess.argtypes = [w.HANDLE]
        nt.NtResumeProcess.restype = c.c_long
        if nt.NtResumeProcess(int(child._handle)) != 0:
            raise RuntimeError('Unable to resume contained process')
        for chunk in iter(child.stdout.readline, b''):
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
        return child.wait()
    finally:
        if child and child.poll() is None:
            child.kill()
        k.CloseHandle(job)


if __name__ == '__main__':
    sys.exit(main())
