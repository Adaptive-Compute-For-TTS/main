"""Windows status-file replacement must tolerate readers without losing data."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from training.atomic_io import atomic_replace
from team_review.plan import write
from team_review.run import recoverable_collection_error


def sharing_error():
    error=PermissionError(13,'Access is denied')
    error.winerror=5
    return error


def test_status_json_retries_sharing_conflict_without_truncating_live_file(tmp_path,monkeypatch):
    path=tmp_path/'progress.json';path.write_text('{"old":true}')
    real_replace=os.replace;calls=[]
    def conflict_once(source,destination):
        calls.append((source,destination))
        if len(calls)==1:
            assert json.loads(path.read_text())=={'old':True}
            raise sharing_error()
        return real_replace(source,destination)
    monkeypatch.setattr('training.atomic_io.os.replace',conflict_once)
    write(path,{'completed_observations':227})
    assert json.loads(path.read_text())=={'completed_observations':227}
    assert len(calls)==2


def test_persistent_sharing_conflict_preserves_live_and_pending_files(tmp_path,monkeypatch):
    source=tmp_path/'pending';source.write_text('new')
    destination=tmp_path/'live';destination.write_text('old')
    def denied(*args):raise sharing_error()
    monkeypatch.setattr('training.atomic_io.os.replace',denied)
    with pytest.raises(PermissionError):atomic_replace(source,destination,timeout=0)
    assert source.read_text()=='new' and destination.read_text()=='old'


def test_nonwindows_permission_error_is_not_retried(tmp_path,monkeypatch):
    calls=[]
    def denied(*args):calls.append(args);raise PermissionError(13,'permanent ACL error')
    monkeypatch.setattr('training.atomic_io.os.replace',denied)
    with pytest.raises(PermissionError):atomic_replace(tmp_path/'a',tmp_path/'b')
    assert len(calls)==1


@pytest.mark.skipif(os.name!='nt',reason='Actual Windows FILE_SHARE_DELETE regression')
def test_real_windows_reader_releases_file_and_atomic_write_recovers(tmp_path):
    path=tmp_path/'progress.json';write(path,{'old':True})
    code='''import ctypes,sys,time
from ctypes import wintypes
k=ctypes.WinDLL('kernel32',use_last_error=True)
k.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
k.CreateFileW.restype=wintypes.HANDLE
k.CloseHandle.argtypes=[wintypes.HANDLE]
h=k.CreateFileW(sys.argv[1],0x80000000,3,None,3,128,None)
assert h!=ctypes.c_void_p(-1).value,ctypes.get_last_error()
try:
 print('reader ready',flush=True)
 time.sleep(.35)
finally:k.CloseHandle(h)
'''
    reader=subprocess.Popen([sys.executable,'-c',code,str(path)],stdout=subprocess.PIPE,text=True)
    try:
        assert reader.stdout.readline().strip()=='reader ready'
        write(path,{'completed_observations':228})
        assert json.loads(path.read_text())=={'completed_observations':228}
        reader.wait(timeout=5)
        assert reader.returncode==0
    finally:
        if reader.poll() is None:reader.terminate();reader.wait(timeout=5)
        reader.stdout.close()


@pytest.mark.parametrize('error,expected',[
    ("PermissionError(13, 'Access is denied')",True),
    ("RuntimeError('HIP error')",True),
    ("ValueError('Noise hash differs')",False),
    ("ValueError('timeout in invalid evidence')",False),
    ("AssertionError('reference differs')",False),
    ("FileNotFoundError('missing audio')",False),
])
def test_supervisor_retries_environment_errors_but_keeps_validation_failures_closed(error,expected):
    assert recoverable_collection_error(error) is expected
