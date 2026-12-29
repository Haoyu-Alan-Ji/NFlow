"""Train-only U initialization and ten-start confirmation on MSI."""
import os
from pathlib import Path

GPU_RUN='uinit_20261228_5ff89e6_a'
CPU_RUN='ucpu_20261228_5ff89e6_a'
_root=Path(__file__).resolve().parents[4].name
CPU = _root==CPU_RUN or (_root!=GPU_RUN and os.getenv('NFLOW_U_CPU')=='1')
RUN=CPU_RUN if CPU else GPU_RUN
REMOTE='NFlow/msi_bnn/'+RUN
PRIOR='depth_20261227_dd50bfa_a'
BASE='5ff89e6ea1da1c2f2dfff5d849ec6c9870384732'
