"""Use a device released by our campaign, without touching other jobs."""
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
state_path=ROOT/'runs/campaigns/Common20TenModels/state.json'
out=ROOT/'runs/qualification/A11'
out.mkdir(parents=True,exist_ok=True)
status_path=out/'queue.json'


def save(stage,**kwargs):
    tmp=status_path.with_suffix('.tmp')
    tmp.write_text(json.dumps({'pid':os.getpid(),'stage':stage,'updated_at':time.time(),**kwargs},indent=2)+'\n')
    os.replace(tmp,status_path)


def running(pid):
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


save('waiting_for_device_released_by_our_campaign')
idle_since={}
while True:
    state=json.loads(state_path.read_text())
    models={m:s for m,s in state['models'].items() if m!='_campaign'}
    participants=state.get('participating_models',[])
    # Wait until all participating formal workers have obtained their slots.
    pending=not participants or any(models.get(m,{}).get('stage') in (None,'prepared') for m in participants)
    active={s['device'] for s in models.values() if s['stage'] in ('run','validate','transfer') and 'device' in s}
    available=set(state['devices'])-active if not pending else set()
    idle_since={d:idle_since.get(d,time.monotonic()) for d in available}
    ready=[d for d,t in idle_since.items() if time.monotonic()-t>=30]
    if ready:
        device=min(ready)
        save('running',device=device)
        log=out/'task_check.log'
        # local_env configures the PPU SDK; no external service is launched.
        command=['bash','-c','source "$1/scripts/local_env.sh"; exec "$1/../uvs/SpeechLm/.venv/bin/python" "$1/scripts/check_glm_task.py" --device "$2"',
                 'glm-check',str(ROOT),f'cuda:{device}']
        with log.open('a') as f:
            result=subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        save('completed' if result.returncode==0 else 'failed',device=device,returncode=result.returncode,log=log.relative_to(ROOT).as_posix())
        break
    if 'finished_at' not in state and not running(state['pid']):
        save('blocked',reason='Campaign exited before releasing an unambiguous device')
        break
    time.sleep(10)
