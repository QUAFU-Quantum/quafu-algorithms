"""Simulate QUAFU SDK HTTP responses from the submitted test circuits."""

import json
from urllib.parse import urlsplit


class OfflineTransport:
    """Return deterministic, short-shot receipts derived from the submitted QASM."""

    def __init__(self, backend):
        self.backend = backend
        self.jobs = {}
        self.read_status = set()
        self.read_tasks = set()

    def request(self, method, url, headers, body, connect_timeout, read_timeout):
        from quafu.transport import Response

        parsed = urlsplit(url)
        assert parsed.netloc == "offline.invalid"
        path = parsed.path.removeprefix("/api/v1")
        if method == "GET" and path == f"/backends/{self.backend}/metadata":
            status, payload = 200, {
                "limits": {"max_qubits": 32, "min_shots": 1024, "max_shots": 8192, "shots_step": 1024},
            }
        elif method == "POST" and path == "/jobs":
            request = json.loads(body)
            assert request["target"] == self.backend and request["circuit_level"] == "logical"
            assert request["client_ref"] and headers["Authorization"].startswith("Bearer ")
            job_id = f"mock-page-job-{len(self.jobs) + 1}"
            self.jobs[job_id] = request
            number = len(request["circuits"])
            status, payload = 202, {
                "job_id": job_id, "mode": request["mode"], "status": "Queued", "open": False,
                "n_tasks": number, "task_ids": [f"{job_id}-{seq}" for seq in range(number)],
            }
        else:
            parts = path.split("/")
            assert method == "GET" and parts[1] == "jobs" and parts[2] in self.jobs, (method, url)
            job_id = parts[2]
            request = self.jobs[job_id]
            if parts[3:] == ["status"]:
                self.read_status.add(job_id)
                total = len(request["circuits"])
                status, payload = 200, {
                    "job_id": job_id, "status": "Finished", "open": False,
                    "counts": {"total": total, "finished": total},
                }
            else:
                assert parts[3] == "tasks" and parsed.query == "include=counts,executed", url
                seq = int(parts[4])
                self.read_tasks.add((job_id, seq))
                status, payload = 200, self.task_result(job_id, seq, request)
        return Response(status, {}, json.dumps(payload).encode("utf-8"))

    def task_result(self, job_id, seq, request):
        from qiskit import qasm2

        submitted = request["circuits"][seq]
        circuit = qasm2.loads(submitted["qasm"], custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
        width = circuit.num_clbits
        assert width > 0
        measurements = []
        for instruction in circuit.data:
            if instruction.operation.name == "measure":
                qubit = circuit.find_bit(instruction.qubits[0]).index
                bit = circuit.find_bit(instruction.clbits[0]).index
                measurements.append({"cbit": bit, "virtual_qubit": qubit, "physical_qubit": qubit})
        # Use fewer returned shots than requested to exercise the displayed denominator.
        requested = request["shots"]
        returned = requested - 16
        counts = {"0" * width: 3 * returned // 4, "1" * width: returned // 4}
        return {
            "task_id": f"{job_id}-{seq}", "name": submitted["name"], "status": "Finished",
            "kind": "real", "target": self.backend, "chip": self.backend,
            "job": {"job_id": job_id, "seq": seq},
            "execution": {"shots_requested": requested},
            "circuit": {
                "submitted": {"text": submitted["qasm"]}, "measurements": measurements,
            },
            "result": {
                "bit_order": "c0_rightmost", "n_clbits": width,
                "shots_returned": returned, "counts": counts,
            },
        }


def reject_network(*args, **kwargs):
    raise AssertionError("SDK tests must not use the network")
