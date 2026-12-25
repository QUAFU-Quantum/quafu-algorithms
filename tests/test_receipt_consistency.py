"""Cross-check fixed targets, group identity and device readout before scoring."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

from _offline_transport import OfflineTransport, reject_network
from test_cloud_error_contract import _public_calls, _receipts, _sdk

from quafu_algorithms import AlgorithmExecutionError, deutsch, fidelity_kernel, qrng


class ReceiptConsistencyTests(unittest.TestCase):
    def test_replay_never_reaches_the_sdk(self):
        with patch("quafu_algorithms.execution.quafu._sdk", side_effect=AssertionError("unexpected SDK call")) as load:
            for name, call in _public_calls().items():
                if name != "QRNG":
                    with self.subTest(name=name), self.assertRaises(ValueError):
                        call(backend="replay")
            self.assertEqual(qrng(1, counts={"0": 3}, backend="replay").shots, 3)
            load.assert_not_called()

    def test_inconsistent_first_receipt_keeps_the_whole_batch(self):
        def invalid_group(*args):
            results = _receipts(*args)
            results[0].raw["job"] = {"job_id": "other"}
            return results

        with patch("quafu_algorithms.execution.quafu._sdk", return_value=_sdk(invalid_group)):
            with self.assertRaisesRegex(AlgorithmExecutionError, "job_id") as failed:
                fidelity_kernel([[0, 0]], [[0.1, 0.2], [0.3, 0.4]], backend="Baihua", shots=16)
        self.assertEqual(failed.exception.job_id, "offline-job-1")
        self.assertEqual(len(failed.exception.record["groups"]), 2)

    def test_sdk_target_kinds(self):
        for target, kind, chip in [
            ("sim", "sim", None), ("Dongling-sim", "noisy", "Dongling"),
            ("Dongling-sim-jiuding", "sim", "Dongling"), ("OtherDevice", "real", "OtherDevice"),
        ]:
            def receipts(*args):
                results = _receipts(*args)
                results[0].raw.update(target=target, kind=kind, chip=chip)
                return results

            with self.subTest(target=target), patch("quafu_algorithms.execution.quafu._sdk",
                                                   return_value=_sdk(receipts)):
                self.assertEqual(deutsch(0, 1, backend=target, shots=16).shots, 12)

    def test_fixed_target_chip_is_checked_even_when_sdk_returns_target_as_backend(self):
        for target, kind in (("sim", "sim"), ("Baihua-sim", "noisy"),
                             ("Baihua-sim-jiuding", "sim"), ("Baihua", "real")):
            def receipts(*args):
                results = _receipts(*args)
                results[0].raw.update(target=target, kind=kind, chip=chip)
                return results

            with self.subTest(target=target), patch("quafu_algorithms.execution.quafu._sdk",
                                                   return_value=_sdk(receipts)):
                chip = None  # Older receipts may omit the chip.
                self.assertEqual(deutsch(0, 1, backend=target, shots=16).shots, 12)
                chip = "Dongling"
                with self.assertRaisesRegex(AlgorithmExecutionError, "chip") as failed:
                    deutsch(0, 1, backend=target, shots=16)
                self.assertEqual(failed.exception.job_id, "offline-job-2")
                self.assertEqual(failed.exception.record["groups"][0]["shots_returned"], 12)

    def test_executed_classical_bits_must_exactly_match_the_receipt(self):
        def routed(*args):
            results = _receipts(*args)
            results[0].raw["circuit"]["executed"] = {"text": "OPENQASM 2.0; " + program}
            return results

        with patch("quafu_algorithms.execution.quafu._sdk", return_value=_sdk(routed)):
            for program in (
                "qreg q[2]; creg c[2]; measure q -> c;",
                "qreg q[2]; creg c[1]; h q[0];",
                "qreg q[2]; creg c[2]; measure q[0] -> c[1];",
                "qreg q[2]; creg c[1]; measure q[0] -> c[0]; measure q[1] -> c[0];",
                "qreg a[1]; qreg b[1]; creg c[2]; measure a[0] -> c[0]; measure b[0] -> c[1];",
            ):
                with self.subTest(program=program):
                    with self.assertRaisesRegex(AlgorithmExecutionError, "classical bit") as failed:
                        deutsch(0, 1, backend="Baihua", shots=16)
                    self.assertTrue(failed.exception.job_id)
                    self.assertEqual(failed.exception.record["groups"][0]["counts"], {"0": 12})

            # A register-relative wire is ambiguous, but the two classical bits are known.
            program = "qreg a[1]; qreg b[1]; creg c[2]; measure a[0] -> c[0]; measure b[0] -> c[1];"
            self.assertEqual(qrng(2, backend="Baihua", shots=16).shots, 12)

    def test_swapped_final_wires_are_checked_by_cbit(self):
        def routed(*args):
            results = _receipts(*args)
            receipt = results[0]
            receipt.measurements.reverse()
            for item in receipt.measurements:
                item["physical_qubit"] = 7 - item["cbit"]
            circuit = receipt.raw["circuit"]
            circuit["layout"] = {"initial": [6, 7], "final": final}
            circuit["executed"] = {"text": (
                'OPENQASM 2.0; qreg q[8]; creg c[2]; native_gate q[7];'
                'measure q[7] -> c[0]; measure q[6] -> c[1];'
            )}
            return results

        with patch("quafu_algorithms.execution.quafu._sdk", return_value=_sdk(routed)):
            final = [7, 6]
            self.assertEqual(qrng(2, backend="Baihua", shots=16).shots, 12)
            final = [6, 7]
            with self.assertRaisesRegex(AlgorithmExecutionError, "final layout"):
                qrng(2, backend="Baihua", shots=16)

    def test_missing_physical_qubit_does_not_hide_conflicts(self):
        def routed(*args):
            results = _receipts(*args)
            receipt = results[0]
            # Only c[1] carries a physical index. Both other sources describe c[0].
            receipt.measurements[1]["physical_qubit"] = 6
            circuit = receipt.raw["circuit"]
            circuit["layout"] = {"final": final}
            circuit["executed"] = {"text": "OPENQASM 2.0; qreg q[8]; creg c[2]; "
                                   + first_readout + " measure q[6] -> c[1];"}
            return results

        with patch("quafu_algorithms.execution.quafu._sdk", return_value=_sdk(routed)):
            final, first_readout = [5, 6], "measure q[5] -> c[0];"
            self.assertEqual(qrng(2, backend="Baihua", shots=16).shots, 12)
            for final, first_readout in [
                ([5, 6], "measure q[7] -> c[0];"),
                ([6, 6], "measure q[6] -> c[0];"),
                (["bad", 6], "measure q[5] -> c[0];"),
                ([-1, 6], "measure q[5] -> c[0];"),
                ([5, 6], ""),
            ]:
                with self.subTest(final=final, readout=first_readout), \
                        self.assertRaises(AlgorithmExecutionError) as failed:
                    qrng(2, backend="Baihua", shots=16)
                self.assertTrue(failed.exception.job_id)
                self.assertEqual(failed.exception.record["groups"][0]["shots_returned"], 12)

    @unittest.skipUnless(find_spec("quafu"), "requires quafu-sdk")
    def test_sdk_rejects_conflicting_metadata_even_if_derived_backend_matches(self):
        from quafu import client as client_module

        for key in ("job", "kind", "target", "error", "shots_returned", "physical_qubit", "matching",
                    "legacy", "assumed", "final layout"):
            transport = OfflineTransport("Baihua")
            original = transport.task_result

            def edit(job_id, seq, request):
                raw = original(job_id, seq, request)
                raw["error"] = {"category": None, "stage": None, "retryable": None, "detail": None, "vars": None}
                if key == "job":
                    raw["job"]["job_id"] = "other"
                elif key == "error":
                    raw["error"]["category"] = "device.executionFailed"
                elif key == "kind":
                    raw.update(kind="sim", chip=None)
                elif key == "target":
                    raw["target"] = "sim"
                elif key == "shots_returned":
                    raw["execution"]["shots_returned"] = 1007
                else:
                    circuit = raw["circuit"]
                    circuit["executed"] = {"text": (
                        'OPENQASM 2.0; include "qelib1.inc"; qreg q[8]; creg c[1];\n'
                        '// measure q[7] -> c[0];\nmeasure q[5] -> c[0];'
                    )}
                    if key == "final layout":
                        circuit["measurements"][0].pop("physical_qubit")
                        circuit["layout"] = {"final": [7, 6]}
                    elif key == "legacy":
                        circuit["measurements"][0].pop("physical_qubit")
                        raw["job"].pop("job_id")
                    elif key == "assumed":
                        circuit["executed"]["executed_source"] = "assumed_passthrough"
                    else:
                        circuit["measurements"][0]["physical_qubit"] = 5 if key == "matching" else 7
                return raw

            client = client_module.Client(api_key="qf_" + "x" * 32, base_url="https://offline.invalid",
                                          _transport=transport)
            with self.subTest(field=key), patch.object(client_module, "Client", return_value=client), \
                    patch.object(transport, "task_result", side_effect=edit), \
                    patch("socket.getaddrinfo", reject_network), patch("socket.socket.connect", reject_network):
                if key in ("matching", "legacy", "assumed"):
                    self.assertEqual(deutsch(0, 1, backend="Baihua").shots, 1008)
                else:
                    with self.assertRaisesRegex(AlgorithmExecutionError, key) as failed:
                        deutsch(0, 1, backend="Baihua")
                    self.assertIn(failed.exception.job_id, transport.jobs)
                    self.assertEqual(failed.exception.record["groups"][0]["shots_returned"], 1008)
