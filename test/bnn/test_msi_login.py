"""The login name is local, optional on import and never part of a source snapshot."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.bnn.ablation4 import deploy, monitor
from experiments.bnn.msi_bnn import client


class LoginTests(unittest.TestCase):
    def test_lookup(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(os, "environ", {}):
            root = Path(temp)
            config = root / "data/bnn/msi-user.txt"
            config.parent.mkdir(parents=True)
            with patch.object(client, "HERE", root / "experiments/bnn/msi_bnn"):
                with self.assertRaises(ValueError):
                    client.msi_user()
                config.write_text("example_user\n", encoding="utf-8")
                self.assertEqual(client.msi_host(), "example_user@login.msi.umn.edu")
                os.environ["NFLOW_MSI_USER"] = "different"
                self.assertEqual(client.msi_user(), "different")
                for value in ("user@example.com", "-v", "user\nother", "user;echo"):
                    os.environ["NFLOW_MSI_USER"] = value
                    with self.assertRaises(ValueError):
                        client.msi_host()

    @patch.object(os, "environ", {"NFLOW_MSI_USER": "sample"})
    def test_remote_home_and_read_only_status(self):
        expected = "$HOME/NFlow/msi_bnn/" + deploy.RUN
        self.assertIn(expected, deploy.script(deploy.LOCAL, deploy.RUN, "status"))
        with patch.object(monitor.subprocess, "run") as remote:
            remote.return_value.stdout = b""
            remote.return_value.returncode = 0
            for action in ("status", "recover"):
                monitor.request(action, False)
                command = remote.call_args.args[0]
                self.assertEqual(command[-2], "sample@login.msi.umn.edu")
                self.assertIn(expected, command[-1])
                self.assertEqual("schedule recover" in command[-1], action == "recover")
