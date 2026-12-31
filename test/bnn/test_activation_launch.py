"""Deployment constraints without a cluster connection or experiment files."""
from unittest import TestCase
from experiments.bnn.activation600 import bundle, launch


INVENTORY = """msismall*|tmpdisk:420000|mix|18|257100+|4-00:00:00
  MaxNodes=1 MaxTime=4-00:00:00
  State=UP QoS=common_agate
MaxArraySize            = 100001
tester|lab
lab|||normal|5000|4500||
common_agate|cpu=17000,gres/gpu:a100=40,mem=80T||||
Project storage writable
Quota for user 'tester'
Usage        | 53.12 GB
Quota        | 200.00 GB
Usage        | 378,280
Quota        | 1,000,000
Quota for group 'lab'
Usage        | 2.34 TB
Quota        | 4.00 TB
Usage        | 995,668
Quota        | 5,000,000
inspection-finished
"""


class TestDeployment(TestCase):
    def test_quota_and_resources(self):
        q=launch.site_from(INVENTORY,'tester')
        self.assertEqual((q['available_gb'],q['available_files'],q['group_gb'],q['group_files']),
                         (146,621720,1660,4004332))
        self.assertEqual((q['account_cpus'],q['account_mem_gb'],q['max_submitted'],q['max_array']),
                         (17000,80000,4500,100000))
        for missing in ('Project storage writable','State=UP','inspection-finished',
                        'Quota for user','4-00:00:00','msismall','Quota for group'):
            with self.assertRaises(ValueError):
                launch.site_from(INVENTORY.replace(missing,'?'),'tester')
        with self.assertRaises(ValueError):
            launch.site_from(INVENTORY.replace('53.12 GB','199.99 GB'),'tester')

    def test_historical_seeds(self):
        self.assertEqual(bundle.historical_seeds({'tasks':[{'run_seed':9308},{'data_seed':9450}],
             'not_a_key':9320,'rows':9449,'streams':{'9349':{}}}),[9308,9349,9450])
        self.assertEqual(bundle.historical_seeds({'seed':[9288,9299,9350,9451]}),[])
