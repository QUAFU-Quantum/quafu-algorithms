"""Exercise public cloud calls against SDK-shaped responses without network I/O."""

import unittest
from contextlib import contextmanager
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

import numpy as np
from qiskit import QuantumCircuit, qasm2

from _offline_transport import OfflineTransport, reject_network

from quafu_algorithms import (
    AlgorithmExecutionError, QCBMModel, QUBOProblem, VQCModel, VQEExecutionError, amplitude_estimation,
    deutsch, fidelity_kernel, grover_adaptive_search, qaoa, qcbm, qrng, vqc, vqe,
)
from quafu_algorithms.algorithms.vqe import _collect_baihua_energy


BACKEND = "Baihua"
REQUESTED = 16
RETURNED = 12
TIMEOUT = 0.25
CREATED_AT = "2026-10-02T03:04:05Z"
OPTIONS = {"backend": BACKEND, "shots": REQUESTED, "timeout": TIMEOUT}


class SDKError(Exception):
    """Match the SDK error base class at the adapter boundary."""


class SDKTimeout(SDKError):
    """Match the SDK timeout contract that carries the submitted group ID."""

    def __init__(self, job_id):
        super().__init__(f"Timed out waiting for {job_id}")
        self.job_id = job_id


def _rotation(angle):
    circuit = QuantumCircuit(1)
    circuit.ry(angle, 0)
    return circuit


def _public_calls():
    """Small inputs chosen separately from the page examples, using cloud-capable modes."""
    return {
        "VQE": partial(vqe, {"Z": 0.7}, _rotation(0.17), max_rounds=0, **OPTIONS),
        "QAOA": partial(
            qaoa, QUBOProblem(2, linear=(-2, 1)), initial=(0.2, 0.3), max_rounds=0, **OPTIONS,
        ),
        "QRNG": partial(qrng, n_qubits=3, **OPTIONS),
        "Grover": partial(
            grover_adaptive_search, [3, 0, 2, 1], threshold=1, iterations=1, max_rounds=1,
            rng=np.random.default_rng(27), **OPTIONS,
        ),
        "Kernel": partial(fidelity_kernel, [[0.13, 0.27]], [[0.62, 0.45]], **OPTIONS),
        "MLAE": partial(amplitude_estimation, _rotation(0.31), objective_qubit=0, powers=(0,), **OPTIONS),
        "VQC": partial(vqc, (0.15, 0.39), mode="predict", model=VQCModel((0.2, 0.6)), **OPTIONS),
        "QCBM": partial(qcbm, QCBMModel((0.6, 0.8, 1.1)), mode="sample", **OPTIONS),
        "Deutsch": partial(deutsch, 1, 0, **OPTIONS),
    }


def _receipts(job_id, inputs, target, shots):
    results = []
    for seq, submitted in enumerate(inputs):
        # Derive positions from the QASM submitted by the API, as the SDK receipt would.
        circuit = qasm2.loads(submitted["qasm"], custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
        measurements = [
            {"virtual_qubit": circuit.find_bit(step.qubits[0]).index,
             "cbit": circuit.find_bit(step.clbits[0]).index}
            for step in circuit.data if step.operation.name == "measure"
        ]
        results.append(SimpleNamespace(
            task_id=f"{job_id}-{seq}", seq=seq, name=submitted["name"],
            status="Finished", backend=target, bit_order="c0_rightmost",
            n_clbits=circuit.num_clbits, shots_requested=shots, shots_returned=RETURNED,
            counts={"0" * circuit.num_clbits: RETURNED}, measurements=measurements,
            calibration_id="offline-calibration", error=None,
            raw={"timeline": {"created_at": CREATED_AT}, "circuit": {"submitted": {"text": submitted["qasm"]}}},
        ))
    return results


def _sdk(receipts=_receipts, *, submission_error=None):
    jobs = []

    def submit(inputs, *, target, shots, compiler, name):
        job_id = f"offline-job-{len(jobs) + 1}"
        job = SimpleNamespace(
            id=job_id,
            results=Mock(side_effect=lambda *, timeout: receipts(job_id, inputs, target, shots)),
        )
        jobs.append(job)
        return job

    return SimpleNamespace(
        submit=Mock(side_effect=submission_error if submission_error is not None else submit),
        job=Mock(), jobs=jobs, Timeout=SDKTimeout, QuafuError=SDKError, __version__="0.3.0",
    )


class CloudErrorContractTests(unittest.TestCase):
    def assert_submitted_once(self, sdk):
        sdk.submit.assert_called_once()
        sdk.job.assert_not_called()
        self.assertEqual(sdk.submit.call_args.kwargs["target"], BACKEND)
        self.assertEqual(sdk.submit.call_args.kwargs["shots"], REQUESTED)
        self.assertEqual(sdk.submit.call_args.kwargs["compiler"], "qiskit")
        sdk.jobs[0].results.assert_called_once_with(timeout=TIMEOUT)

    @contextmanager
    def _sdk_with_edited_receipt(self, edit_receipt):
        try:
            version("quafu-sdk")
        except PackageNotFoundError:
            self.skipTest("The real SDK transport test requires the optional quafu-sdk dependency")

        from quafu import client as client_module

        transport = OfflineTransport(BACKEND)
        task_result = transport.task_result

        def edited_task_result(job_id, seq, request):
            receipt = task_result(job_id, seq, request)
            edit_receipt(receipt)
            return receipt

        client = client_module.Client(
            api_key="qf_" + "x" * 32, base_url="https://offline.invalid", _transport=transport,
        )
        with patch.object(client_module, "Client", return_value=client), \
             patch.object(transport, "task_result", side_effect=edited_task_result), \
             patch("socket.getaddrinfo", reject_network), \
             patch("socket.socket.connect", reject_network), \
             patch("socket.socket.connect_ex", reject_network):
            yield transport

    def _assert_sdk_receipt_retained(self, error, transport):
        self.assertEqual(set(transport.jobs), {error.job_id})
        self.assertEqual(transport.read_tasks, {(error.job_id, 0)})
        self.assertEqual(error.record["target"], BACKEND)
        group, = error.record["groups"]
        self.assertEqual(group["task_id"], f"{error.job_id}-0")
        self.assertEqual(group["shots_requested"], 1024)
        self.assertEqual(group["shots_returned"], 1008)
        return group

    def test_all_public_calls_keep_real_shot_total_and_receipt(self):
        for name, call in _public_calls().items():
            sdk = _sdk()
            with self.subTest(algorithm=name), patch("quafu_algorithms.execution.quafu._sdk", return_value=sdk):
                result = call()
                record = result.record["rounds"][0] if name == "Grover" else result.record
                self.assertEqual(record["job_id"], "offline-job-1")
                self.assertEqual(record["submitted_at"], CREATED_AT)
                self.assertEqual(record["shots_per_group_requested"], REQUESTED)
                self.assertEqual(len(record["groups"]), 1)
                self.assertEqual(record["groups"][0]["shots_returned"], RETURNED)
                self.assertEqual(record["groups"][0]["task_id"], "offline-job-1-0")
                self.assert_submitted_once(sdk)

    def test_all_public_calls_preserve_sdk_timeout_with_job_id(self):
        timeout = SDKTimeout("offline-job-1")

        def timed_out(job_id, inputs, target, shots):
            raise timeout

        for name, call in _public_calls().items():
            sdk = _sdk(timed_out)
            with self.subTest(algorithm=name), patch("quafu_algorithms.execution.quafu._sdk", return_value=sdk):
                with self.assertRaises(SDKTimeout) as failed:
                    call()
                self.assertIs(failed.exception, timeout)
                self.assertEqual(failed.exception.job_id, sdk.jobs[0].id)
                self.assert_submitted_once(sdk)

    def test_all_public_calls_preserve_task_record_on_sdk_read_failure(self):
        read_error = SDKError("could not read result")

        def read_failed(job_id, inputs, target, shots):
            raise read_error

        for name, call in _public_calls().items():
            sdk = _sdk(read_failed)
            with self.subTest(algorithm=name), patch("quafu_algorithms.execution.quafu._sdk", return_value=sdk):
                with self.assertRaisesRegex(AlgorithmExecutionError, "could not retrieve") as failed:
                    call()
                wrapped = failed.exception
                self.assertEqual(wrapped.job_id, sdk.jobs[0].id)
                self.assertEqual(wrapped.record["target"], BACKEND)
                self.assertEqual(wrapped.record["groups"], [])
                self.assertIs(wrapped.__cause__, read_error)
                self.assert_submitted_once(sdk)

    def test_all_public_calls_reject_mismatched_receipts_with_task_context(self):
        def wrong_bit_order(*args):
            groups = _receipts(*args)
            groups[0].bit_order = "c0_leftmost"
            return groups

        for name, call in _public_calls().items():
            sdk = _sdk(wrong_bit_order)
            with self.subTest(algorithm=name), patch("quafu_algorithms.execution.quafu._sdk", return_value=sdk):
                with self.assertRaisesRegex(AlgorithmExecutionError, "Unknown bit order") as failed:
                    call()
                self.assertEqual(failed.exception.job_id, sdk.jobs[0].id)
                self.assertEqual(failed.exception.record["groups"][0]["task_id"], "offline-job-1-0")
                self.assertEqual(failed.exception.record["groups"][0]["bit_order"], "c0_leftmost")
                self.assert_submitted_once(sdk)

    def test_submission_rejection_surfaces_sdk_error_before_waiting(self):
        rejected = SDKError("backend is unavailable")
        sdk = _sdk(submission_error=rejected)
        with patch("quafu_algorithms.execution.quafu._sdk", return_value=sdk):
            with self.assertRaises(SDKError) as failed:
                deutsch(1, 0, **OPTIONS)
        self.assertIs(failed.exception, rejected)
        sdk.submit.assert_called_once()
        sdk.job.assert_not_called()
        self.assertEqual(sdk.jobs, [])

    def test_failed_circuit_receipt_keeps_good_circuit_and_error_details(self):
        def partial_failure(*args):
            groups = _receipts(*args)
            groups[1].status = "Failed"
            groups[1].counts = None
            groups[1].shots_returned = 0
            groups[1].error = {"category": "device.executionFailed", "stage": "hardware"}
            return groups

        sdk = _sdk(partial_failure)
        with patch("quafu_algorithms.execution.quafu._sdk", return_value=sdk):
            with self.assertRaisesRegex(AlgorithmExecutionError, "offline-job-1-1 did not finish") as failed:
                amplitude_estimation(
                    _rotation(0.31), _rotation(0.62), objective_qubit=0, powers=(0, 1), **OPTIONS,
                )
        self.assertEqual(failed.exception.job_id, "offline-job-1")
        good, bad = failed.exception.record["groups"]
        self.assertEqual(good["counts"], {"0": RETURNED})
        self.assertIsNone(bad["counts"])
        self.assertEqual(bad["error"]["stage"], "hardware")
        self.assert_submitted_once(sdk)

    def test_sdk_rejects_wrong_echoed_qasm_on_a_fresh_submission(self):
        def change_echoed_gate(receipt):
            submitted = receipt["circuit"]["submitted"]
            self.assertIn("h q[0];", submitted["text"])
            submitted["text"] = submitted["text"].replace("h q[0];", "x q[0];", 1)

        with self._sdk_with_edited_receipt(change_echoed_gate) as transport:
            with self.assertRaisesRegex(AlgorithmExecutionError, "submitted QASM") as failed:
                deutsch(0, 1, backend=BACKEND, shots=1024, timeout=1)
        self._assert_sdk_receipt_retained(failed.exception, transport)

    def test_sdk_rejects_invalid_or_reused_physical_qubits(self):
        for mapping in ((-1, 4), (True, 4), (4, 4)):
            with self.subTest(mapping=mapping):
                def change_physical_mapping(receipt):
                    for measurement, physical in zip(receipt["circuit"]["measurements"], mapping):
                        measurement["physical_qubit"] = physical

                with self._sdk_with_edited_receipt(change_physical_mapping) as transport:
                    with self.assertRaisesRegex(AlgorithmExecutionError, "physical qubit") as failed:
                        qrng(2, backend=BACKEND, shots=1024, timeout=1)
                group = self._assert_sdk_receipt_retained(failed.exception, transport)
                self.assertEqual(tuple(row["physical_qubit"] for row in group["measurements"]), mapping)

    def test_sdk_accepts_missing_or_reformatted_optional_receipt_metadata(self):
        def omit_metadata(receipt):
            circuit = receipt["circuit"]
            del circuit["submitted"]
            first, second = circuit["measurements"]
            del first["physical_qubit"]
            second["physical_qubit"] = None

        def reformat_qasm(receipt):
            circuit = receipt["circuit"]
            submitted = circuit["submitted"]
            # The device may remap the executed circuit to different physical wires.
            circuit["executed"] = {
                "text": submitted["text"].replace("qreg q[2];", "qreg q[3];").replace("q[0]", "q[2]"),
            }
            circuit["measurements"][0]["physical_qubit"] = 2
            submitted["text"] = "// Same circuit with a formatting change\n" + submitted["text"]

        for edit_receipt in (omit_metadata, reformat_qasm):
            with self.subTest(edit=edit_receipt.__name__), self._sdk_with_edited_receipt(edit_receipt) as transport:
                result = qrng(2, backend=BACKEND, shots=1024, timeout=1)
                self.assertEqual(result.shots, 1008)
                self.assertEqual(set(transport.jobs), {result.record["job_id"]})

    def test_vqe_lookup_timeout_keeps_sdk_error_without_resubmission(self):
        sdk = _sdk()
        timeout = SDKTimeout("previous-job")
        sdk.job.side_effect = timeout
        with patch("quafu_algorithms.execution.quafu._sdk", return_value=sdk), \
                self.assertRaises(SDKTimeout) as failed:
            _collect_baihua_energy({"Z": 1}, _rotation(0.1), job_id=timeout.job_id, timeout=1)
        self.assertIs(failed.exception, timeout)
        sdk.job.assert_called_once_with(timeout.job_id)
        sdk.submit.assert_not_called()

    def test_vqe_sdk_lookup_outage_keeps_original_job_id_and_error(self):
        with self._sdk_with_edited_receipt(lambda _: None) as transport:
            import quafu
            from quafu import client as client_module
            from quafu.transport import Response

            def unavailable(method, url, *args):
                self.assertEqual(method, "GET")
                self.assertEqual(urlsplit(url).path, "/api/v1/jobs/previous-job/status")
                return Response(503, {}, b'{"message":"offline outage"}')

            with patch.object(client_module.Client(), "_backoff", return_value=None), \
                    patch.object(transport, "request", side_effect=unavailable), \
                    self.assertRaises(VQEExecutionError) as failed:
                _collect_baihua_energy({"Z": 1}, _rotation(0.1), job_id="previous-job", timeout=1)
            self.assertIsInstance(failed.exception.__cause__, quafu.ServerUnavailable)
            self.assertEqual(failed.exception.job_id, "previous-job")
            self.assertEqual(failed.exception.record["job_id"], "previous-job")
            self.assertEqual(failed.exception.record["groups"], [])
            self.assertEqual(transport.jobs, {})

    def test_sdk_batch_read_interruption_can_recover_the_same_job(self):
        try:
            version("quafu-sdk")
        except PackageNotFoundError:
            self.skipTest("The real SDK transport test requires the optional quafu-sdk dependency")

        import quafu
        from quafu import client as client_module
        from quafu.transport import Response

        transport = OfflineTransport(BACKEND)
        original_request = transport.request
        interrupted = True

        def request(method, url, *args):
            if interrupted and method == "GET" and urlsplit(url).path.endswith("/tasks/1"):
                return Response(503, {}, b'{"message":"offline outage"}')
            return original_request(method, url, *args)

        client = client_module.Client(
            api_key="qf_" + "x" * 32, base_url="https://offline.invalid", _transport=transport,
        )
        with patch.object(client_module, "Client", return_value=client), \
             patch.object(client, "_backoff", return_value=None), \
             patch.object(transport, "request", side_effect=request) as http, \
             patch("socket.getaddrinfo", reject_network), \
             patch("socket.socket.connect", reject_network), \
             patch("socket.socket.connect_ex", reject_network):
            with self.assertRaises(AlgorithmExecutionError) as failed:
                amplitude_estimation(
                    _rotation(0.31), _rotation(0.62), objective_qubit=0, powers=(0, 1),
                    backend=BACKEND, shots=1024, timeout=1,
                )

            job_id = failed.exception.job_id
            self.assertEqual(set(transport.jobs), {job_id})
            self.assertEqual(transport.read_tasks, {(job_id, 0)})
            self.assertIsInstance(failed.exception.__cause__, quafu.ServerUnavailable)
            # Job.results() returns the whole list or raises. The SDK read
            # task zero, but did not pass its result back to the algorithm.
            self.assertEqual(failed.exception.record["groups"], [])

            interrupted = False
            results = quafu.job(job_id).results(timeout=1)
            self.assertEqual([result.task_id for result in results], [f"{job_id}-0", f"{job_id}-1"])
            self.assertEqual([result.shots_returned for result in results], [1008, 1008])
            self.assertEqual(sum(call.args[0] == "POST" for call in http.call_args_list), 1)

    def test_later_grover_timeout_keeps_completed_round_and_both_job_ids(self):
        timeout = SDKTimeout("offline-job-2")

        def second_round_times_out(job_id, inputs, target, shots):
            if job_id == timeout.job_id:
                raise timeout
            return _receipts(job_id, inputs, target, shots)

        sdk = _sdk(second_round_times_out)
        with patch("quafu_algorithms.execution.quafu._sdk", return_value=sdk):
            with self.assertRaises(SDKTimeout) as failed:
                grover_adaptive_search(
                    [3, 0, 2, 1], threshold=1, iterations=1, max_rounds=2,
                    rng=np.random.default_rng(27), **OPTIONS,
                )
        self.assertIs(failed.exception, timeout)
        self.assertEqual(failed.exception.job_id, sdk.jobs[1].id)
        self.assertEqual(len(failed.exception.completed_records), 1)
        self.assertEqual(failed.exception.completed_records[0]["job_id"], sdk.jobs[0].id)
        self.assertEqual(failed.exception.completed_rounds[0].counts, {"00": RETURNED})
        self.assertEqual(sdk.submit.call_count, 2)
        sdk.job.assert_not_called()
