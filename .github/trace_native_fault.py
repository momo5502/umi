import ctypes as c
from ctypes import wintypes as w
import os
import struct
import subprocess
import sys
import time

class Record(c.Structure):
    _fields_ = [('code', w.DWORD), ('flags', w.DWORD), ('nested', c.c_void_p), ('address', c.c_void_p), ('count', w.DWORD), ('info', c.c_size_t * 15)]
class ExceptionInfo(c.Structure):
    _fields_ = [('record', Record), ('first', w.DWORD)]
class Data(c.Union):
    _fields_ = [('exception', ExceptionInfo), ('raw', c.c_ubyte * 160)]
class Event(c.Structure):
    _fields_ = [('code', w.DWORD), ('pid', w.DWORD), ('tid', w.DWORD), ('data', Data)]
class Memory(c.Structure):
    _fields_ = [('base', c.c_void_p), ('allocation', c.c_void_p), ('allocation_prot', w.DWORD), ('partition', w.WORD), ('size', c.c_size_t), ('state', w.DWORD), ('prot', w.DWORD), ('kind', w.DWORD)]

k = c.WinDLL('kernel32', use_last_error=True)
p = c.WinDLL('psapi', use_last_error=True)
k.WaitForDebugEventEx.argtypes = [c.POINTER(Event), w.DWORD]
k.ContinueDebugEvent.argtypes = [w.DWORD, w.DWORD, w.DWORD]
k.OpenThread.argtypes = [w.DWORD, w.BOOL, w.DWORD]
k.OpenThread.restype = w.HANDLE
k.GetThreadContext.argtypes = [w.HANDLE, c.c_void_p]
k.ReadProcessMemory.argtypes = [w.HANDLE, c.c_void_p, c.c_void_p, c.c_size_t, c.POINTER(c.c_size_t)]
k.VirtualQueryEx.argtypes = [w.HANDLE, c.c_void_p, c.POINTER(Memory), c.c_size_t]
k.VirtualQueryEx.restype = c.c_size_t
k.CloseHandle.argtypes = [w.HANDLE]
p.GetMappedFileNameW.argtypes = [w.HANDLE, c.c_void_p, w.LPWSTR, w.DWORD]

def location(process, address):
    name = c.create_unicode_buffer(2048)
    p.GetMappedFileNameW(process, address, name, len(name))
    region = Memory()
    k.VirtualQueryEx(process, address, c.byref(region), c.sizeof(region))
    return f'{name.value} allocation={region.allocation or 0:#x} offset={address-(region.allocation or 0):#x}'

def memory(process, address, length):
    buffer = c.create_string_buffer(length)
    copied = c.c_size_t()
    k.ReadProcessMemory(process, address, buffer, length, c.byref(copied))
    return buffer.raw[:copied.value]

name = sys.argv[2] if len(sys.argv) > 2 else 'fault_exit_clears_host_ac_and_df_without_changing_guest_flags'
environment = os.environ.copy()
environment['UMI_REVIEW_HOST_FLAGS_CHILD'] = name
child = subprocess.Popen([sys.argv[1], '--exact', name, '--nocapture'], env=environment, creationflags=2)
process = int(child._handle)
deadline = time.monotonic() + 30
while time.monotonic() < deadline:
    event = Event()
    if not k.WaitForDebugEventEx(c.byref(event), 2000):
        continue
    disposition = 0x10002
    if event.code == 1:
        record = event.data.exception.record
        print(f'exception code={record.code:#x} first={event.data.exception.first} address={record.address or 0:#x} params={list(record.info[:record.count])}', flush=True)
        thread = k.OpenThread(0x48, False, event.tid)
        raw = c.create_string_buffer(1248)
        aligned = (c.addressof(raw) + 15) & ~15
        c.c_uint32.from_address(aligned + 48).value = 0x100003
        if k.GetThreadContext(thread, aligned):
            rip = c.c_uint64.from_address(aligned + 248).value
            rsp = c.c_uint64.from_address(aligned + 152).value
            flags = c.c_uint32.from_address(aligned + 68).value
            registers = struct.unpack('<16Q', c.string_at(aligned + 120, 128))
            print(f'rip={rip:#x} rsp={rsp:#x} flags={flags:#x} {location(process, rip)}', flush=True)
            print('registers=', [hex(value) for value in registers], flush=True)
            print('instructions=', memory(process, rip, 48).hex(' '), flush=True)
            stack = memory(process, rsp, 256)
            print('stack=', [hex(value) for value in struct.unpack('<' + 'Q' * (len(stack)//8), stack[:len(stack)//8*8])], flush=True)
        k.CloseHandle(thread)
        if record.code != 0x80000003:
            disposition = 0x80010001
    elif event.code in (3, 6):
        handle = c.c_void_p.from_buffer(event.data.raw).value
        if handle:
            k.CloseHandle(handle)
    k.ContinueDebugEvent(event.pid, event.tid, disposition)
    if event.code == 5:
        result = child.wait(timeout=5)
        print(f'child exit={result:#x}', flush=True)
        sys.exit(0 if result == 0 else 1)
child.kill()
raise RuntimeError('native debugger capture deadline exceeded')
