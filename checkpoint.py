"""Read-only excerpt from the F01 restart checks.

Pass the case directory as a pathlib.Path and the exact time directory name.
This function expects 20 uncompressed partitions for this specific mesh/run.
The original project imports TAU and FIELDS. The same values are inlined here.
"""
import re

TAU = 0.0008831022112576653  # chord / free-stream velocity, seconds
FIELDS = ['U', 'U_0', 'p', 'p_0', 'rho', 'rho_0', 'phi', 'phi_0', 'k', 'k_0', 'omega', 'omega_0', 'T', 'alphat', 'nut', 'uniform/time']


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def time_stamp(c,tag):
    stamp=(c/'processor0'/tag/'uniform/time').read_text()
    index=int(re.search(r'(?m)^index\s+(\d+);',stamp)[1])
    dt=float(re.search(r'(?m)^deltaT\s+([^;]+);',stamp)[1])
    value=float(re.search(r'(?m)^value\s+([^;]+);',stamp)[1])
    require(0<dt<.025*TAU and abs(value-float(tag))<1e-12,'invalid checkpoint clock')
    keys=FIELDS+(['T_0'] if any((c/f'processor{i}'/tag/'T_0').is_file() for i in range(20)) else [])
    for i in range(20):
        folder=c/f'processor{i}'/tag
        require((folder/'uniform/time').read_text()==stamp,'rank clock mismatch')
        for key in keys:
            with (folder/key).open('rb') as f:
                f.seek(-100,2)
                require(f.read().rstrip().endswith(b'********** //'),'truncated '+str(folder/key))
    return index,dt
