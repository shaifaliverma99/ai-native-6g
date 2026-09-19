"""Real host/GPU telemetry. Reports the machine, never the simulated network."""
import platform, torch
try: import psutil
except ImportError: psutil=None

def gpu():
    if not torch.cuda.is_available():
        return {'available':False,'name':'n/a','cuda':torch.version.cuda or 'n/a',
                'total_mib':0.0,'allocated_mib':0.0,'capability':'n/a'}
    p=torch.cuda.get_device_properties(0)
    return {'available':True,'name':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,
            'total_mib':p.total_memory/2**20,'allocated_mib':torch.cuda.memory_allocated()/2**20,
            'capability':f'{p.major}.{p.minor}'}

def host():
    d={'python':platform.python_version(),'torch':torch.__version__,
       'platform':platform.platform(),'cpu_count':None,'cpu_percent':None,
       'ram_total_gb':None,'ram_used_percent':None}
    if psutil:
        d.update(cpu_count=psutil.cpu_count(),cpu_percent=psutil.cpu_percent(interval=0.15),
                 ram_total_gb=psutil.virtual_memory().total/2**30,
                 ram_used_percent=psutil.virtual_memory().percent)
    return d

def device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'
