"""One fixed RWF cohort. A remote deployment is bound to its batch directory."""
import os
from pathlib import Path

GPU_RUN = 'rwf_20261229_09c3115_a'
CPU_RUN = 'rwfcpu_20261229_09c3115_a'
_root = Path(__file__).resolve().parents[4].name
CPU = _root == CPU_RUN or (_root != GPU_RUN and os.getenv('NFLOW_RWF_CPU', '1') == '1')
RUN = CPU_RUN if CPU else GPU_RUN
BASE = '09c31159a033a2a50ae39068c6403c5ec025ed34'
PRIOR = 'depth_20261227_dd50bfa_a'
REMOTE = 'NFlow/msi_bnn/'+RUN
