"""Create the shared task group record for cloud algorithm results."""


def new_record(job_id, target, sdk_version, shots):
    """Initialize the task metadata before SDK results fill in the groups."""

    return {
        "source": "cloud",
        "job_id": job_id,
        "target": target,
        "date": None,
        "submitted_at": None,
        "sdk_version": sdk_version,
        "shots_per_group_requested": shots,
        "groups": [],
    }
