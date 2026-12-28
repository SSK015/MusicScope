import os, sys, json, socket, datetime
from pathlib import Path
group=next(s.split(':',2)[2] for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
folder=Path('/sys/fs/cgroup')/group.lstrip('/')
cpu=(folder/'cpu.max').read_text().strip()
memory=(folder/'memory.max').read_text().strip()
swap=(folder/'memory.swap.max').read_text().strip()
assert cpu.split()[0]!='max' and memory!='max' and swap=='0'
record=dict(host=socket.gethostname(),time=datetime.datetime.now(datetime.timezone.utc).isoformat(),cgroup=group,cpu_max=cpu,memory_max=memory,swap_max=swap,parallelism=os.environ['MAX_JOBS'],command=sys.argv[1:])
print(json.dumps(record),flush=True)
logs=Path(__file__).resolve().parents[1]/'logs'
logs.mkdir(exist_ok=True)
with (logs/'resource-limits.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
os.execvp(sys.argv[1],sys.argv[1:])
