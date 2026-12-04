"""Build mutable legacy records for tests of the retained Record API."""

import wfdb


def read_mutable_record(
    path,
    *,
    start=0,
    stop=None,
    channels=None,
    kind="physical",
    layout="uniform",
    combine_segments=True,
    signal_alignment="aligned",
    resolution=64,
    force_channels=True,
    channel_names=None,
    missing_channels="error",
):
    """Translate former read_record options to the retained rdrecord reader."""
    if missing_channels != "error":
        raise ValueError("This test helper only supports strict channel names")
    return wfdb.rdrecord.__wrapped__(
        path,
        sampfrom=start,
        sampto=stop,
        channels=channels,
        physical=kind == "physical",
        m2s=combine_segments,
        smooth_frames=layout == "uniform",
        ignore_skew=signal_alignment == "raw",
        return_res=resolution,
        force_channels=force_channels,
        channel_names=channel_names,
    )
