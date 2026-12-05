"""Linux process ownership, persistent status and terminal-independent launch."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from .cli import write


def acquire(directory):
    directory.mkdir(parents=True,exist_ok=True)
    lock=(directory/'owner.lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise SystemExit(f'同一方法已经运行，请查看 {directory}/status.json')
    return lock


def detach(argv,directory,lock):
    log=directory/'run.log'
    env=dict(os.environ,ETCRC_LOCK_FD=str(lock.fileno()),PYTHONUNBUFFERED='1')
    with log.open('a') as stream:
        proc=subprocess.Popen([sys.executable,'-u',*argv],env=env,stdin=subprocess.DEVNULL,
            stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
    print(f'后台进程 PID {proc.pid}，日志 {log}')
    return proc


def status(directory,state,**fields):
    write(directory/'status.json',dict(state=state,pid=os.getpid(),time=time.time(),**fields))
