"""Single-instance IBM Open Plan job mode, for qiskit-ibm-runtime 0.53.0."""

from datetime import datetime
from math import isfinite
from numbers import Integral
import re

from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2


def _open_instances(service):
    return {x["crn"] for x in service.instances() if x.get("plan") == "open" and x.get("crn")}


def _hardware(backend):
    return (backend.is_mock is False and backend.configuration().simulator is False
            and backend.num_qubits >= 7)


def _available(usage):
    # Runtime normally only warns if exhausted. Refuse an unknown balance too.
    balances = [usage[key] for key in ("usage_remaining_seconds", "usage_remaining_ru")
                if usage.get(key) is not None]
    return (not usage.get("usage_limit_reached") and bool(balances)
            and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                    and isfinite(x) and x > 0 for x in balances))


def _timestamp(value):
    if value is None or isinstance(value, datetime):
        return value
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _elapsed(first, last):
    return (last - first).total_seconds() if first and last else None


class _OpenPlan:
    def __init__(self, service, backend, crn):
        self._service, self.backend, self._crn = service, backend, crn
        self._verify()

    def _verify(self):
        # 0.53 routes requests via backend._instance, not just active_instance().
        if (self._service.is_local or self._crn not in _open_instances(self._service)
                or self._service.active_instance() != self._crn
                or self.backend.service is not self._service
                or self.backend._instance != self._crn or not _hardware(self.backend)):
            raise RuntimeError("Cannot verify a pinned physical IBM Open Plan device.")

    def submit(self, isa, values, shots):
        """Submit one PUB. Each parameter row receives exactly 'shots' shots."""
        if not isinstance(shots, Integral) or isinstance(shots, bool) or shots < 1:
            raise ValueError("A positive integer shot count is required.")
        self._verify()
        status = self.backend.status()
        if not status.operational or status.status_msg != "active":
            raise RuntimeError("The selected IBM device is not active.")
        if not _available(self._service.usage()):
            raise RuntimeError("Open Plan time exhausted or remaining quota unverifiable.")
        sampler = SamplerV2(mode=self.backend, options={
            "execution": {"init_qubits": True, "meas_type": "classified"},
            "twirling": {"enable_gates": False, "enable_measure": False},
            "dynamical_decoupling": {"enable": False},
        })
        if sampler.mode is not None:
            raise RuntimeError("Close any active session or batch before submitting.")
        pub = isa if values is None else (isa, values)
        return sampler.run([pub], shots=int(shots), dry_run=False)

    def _check_job(self, job):
        self._verify()
        backend = job.backend()
        if (not backend or job.instance != self._crn or backend.name != self.backend.name
                or not _hardware(backend)):
            raise RuntimeError("Job is outside the selected Open Plan device.")

    def retrieve(self, job_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", job_id):
            raise ValueError("Invalid IBM job ID.")
        self._verify()
        job = self._service.job(job_id)
        self._check_job(job)
        if job.job_id() != job_id:
            raise RuntimeError("IBM returned a different job ID.")
        return job

    def details(self, job):
        """Return selected public metadata only. Server durations exclude client work."""
        self._check_job(job)
        status = job.status()
        metrics = job.metrics()
        dates = {key: _timestamp((metrics.get("timestamps") or {}).get(key))
                 for key in ("created", "running", "finished")}
        raw = metrics.get("usage") or {}
        usage = {key: raw[key] for key in ("status", "qpu_charge_time_seconds",
                 "quantum_seconds", "value", "unit") if key in raw}
        finalized = usage.get("status") in ("complete", "completed", "finalized")
        seconds = usage.get("qpu_charge_time_seconds", usage.get("quantum_seconds"))
        return {
            "job_id": job.job_id(), "backend": self.backend.name, "status": status,
            "timestamps": {k: v.isoformat() if v else None for k, v in dates.items()},
            "queue_seconds": _elapsed(dates["created"], dates["running"]),
            "execution_seconds": _elapsed(dates["running"], dates["finished"]),
            "usage": usage, "qpu_seconds": seconds if finalized else None,
        }


def connect(profile="droplet-open", backend_name=None):
    """Select hardware using a named saved profile. Never alter the account file."""
    if not isinstance(profile, str) or not profile.strip():
        raise ValueError("Specify a saved IBM account name.")
    discovery = QiskitRuntimeService(name=profile, plans_preference=["open"])
    allowed = _open_instances(discovery)
    candidates = []
    for backend in discovery.backends(name=backend_name, min_num_qubits=7, include_mocks=False):
        if backend._instance not in allowed or not _hardware(backend):
            continue
        if backend_name is not None:
            # Allow retrieval from an inactive device. Submission checks status.
            if backend.name == backend_name:
                candidates.append((0, backend.name, backend._instance))
        else:
            status = backend.status()
            if status.operational and status.status_msg == "active":
                candidates.append((status.pending_jobs, backend.name, backend._instance))
    if not candidates:
        raise RuntimeError("No matching physical device available on a verified Open Plan.")
    _, name, crn = min(candidates)
    # Re-open with only one instance so SDK job lookup cannot fall back to others.
    service = QiskitRuntimeService(name=profile, instance=crn, plans_preference=["open"])
    matches = service.backends(name=name, instance=crn, min_num_qubits=7, include_mocks=False)
    if len(matches) != 1 or matches[0].name != name:
        raise RuntimeError("Could not pin the selected device to the Open Plan.")
    return _OpenPlan(service, matches[0], crn)
