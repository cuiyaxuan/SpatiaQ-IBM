"""Serialization helpers for IBM Runtime SamplerV2 results."""

from datetime import datetime, timezone

from io_utils import atomic_json


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def public_usage(usage):
    """Keep quota numbers only; drop the instance CRN, account ID and plan ID."""
    keep = ("usage_consumed_seconds", "usage_limit_seconds", "usage_remaining_seconds")
    return {key: usage[key] for key in keep if key in usage}


def extract_counts(result):
    records = []
    for pub_result in result:
        measurement = getattr(pub_result.data, "meas", None)
        if measurement is None:
            raise RuntimeError("Sampler result has no 'meas' classical register")
        records.append({str(key): int(value) for key, value in measurement.get_counts().items()})
    return records


def safe_usage(job):
    try:
        value = job.usage()
    except Exception as error:
        return {"unavailable": str(error)}
    return value if isinstance(value, (dict, str, int, float, bool)) or value is None else str(value)


def save_completed_job(job, job_record, output_path):
    counts = extract_counts(job.result())
    if len(counts) != len(job_record["samples"]):
        raise RuntimeError(f"received {len(counts)} results for {len(job_record['samples'])} samples")
    completed = {
        **job_record, "retrieved_at": utc_now(), "status": str(job.status()),
        "usage": safe_usage(job),
        "counts": [
            {"sample_id": row["sample_id"], "counts": values}
            for row, values in zip(job_record["samples"], counts)
        ],
    }
    atomic_json(completed, output_path)
    return completed

