"""Compiled equivalent of arctic_viewer.prepare.visibility (two-sided rays)."""
import ctypes
import hashlib
from pathlib import Path
import subprocess
import numpy as np
src=Path(__file__).with_name('visibility.cpp')
lib=Path('/tmp')/('mamma_visibility_'+hashlib.sha256(src.read_bytes()).hexdigest()[:12]+'.so')
if not lib.exists():
 subprocess.run(['g++','-O3','-shared','-fPIC',str(src),'-o',str(lib)],check=True)
fn=ctypes.CDLL(str(lib)).visible
arr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
fn.argtypes=[arr,ctypes.c_int,arr,ctypes.c_int,ctypes.c_double,np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')]
fn.restype=None

def visibility(points,triangles,tolerance=.001):
 points=np.ascontiguousarray(points,dtype=np.float64);triangles=np.ascontiguousarray(triangles,dtype=np.float64)
 out=np.ones(len(points),dtype=np.uint8)
 fn(points,len(points),triangles,len(triangles),tolerance,out)
 return out.astype(bool)
