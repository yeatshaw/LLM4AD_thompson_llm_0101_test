"""Windows supervisor. Launch one configuration per invocation, never unrelated processes."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def memory():
    buf = (ctypes.c_ulonglong * 8)()
    buf[0] = ctypes.sizeof(buf)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf)):
        raise ctypes.WinError()
    return 100 * (1 - buf[2] / buf[1])


def main():
    label = sys.argv[1]
    offline = sys.argv[2:3] == ['--offline-test']
    token = '' if offline else sys.stdin.readline().strip()
    if not offline and len(token) != 64:
        raise ValueError("Missing token")
    directory = Path('guard')
    directory.mkdir(exist_ok=True)
    history = directory / 'memory.jsonl'
    lock = open(directory / 'admission.lock', 'a+b')
    import msvcrt
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    def log(start=False):
        value = memory()
        with history.open('a') as f:
            f.write(json.dumps(dict(time=time.time(), memory=value, label=label,
                                    start=start, supervisor=os.getpid())) + '\n')
        return value
    if Path(label+'.out').exists():
        raise FileExistsError(label)
    if history.exists():
        events = [json.loads(line) for line in history.read_text().splitlines() if line]
        since = None
        previous = 0
        for event in events:
            if event['start'] or event['memory'] >= 90 or event['time']-previous > 25:
                since = event['time']
            previous = event['time']
        while True:
            now = time.time()
            if now-previous > 25 or since is None:
                since = now
            previous = now
            if log() >= 90:
                (directory/'stop').touch()
            if (directory/'stop').exists():
                raise RuntimeError('Memory trip')
            if now-since >= 1200:
                break
            time.sleep(min(20,1200-(now-since)))
    if log(True) >= 90 or (directory/'stop').exists():
        raise RuntimeError("High memory")
    lock.close()
    with open(label+'.out','xb') as out:
        script = (str(Path(__file__).with_name('study_test.py')) if offline
                  else os.environ.get("STUDY_SCRIPT", "tsp_study.py"))
        proc = subprocess.Popen([sys.executable,'-Bu',script,*sys.argv[3 if offline else 2:]],
                                stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT)
        try:
            proc.stdin.write((token+'\n').encode())
            proc.stdin.close()
            del token
            while proc.poll() is None:
                if log() >= 90:
                    (directory/'stop').touch()
                if (directory/'stop').exists():
                    raise RuntimeError('Memory trip: stop project jobs')
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'], check=True)
        sys.exit(proc.returncode)


if __name__ == '__main__':
    main()
