"""Shared Franka settings, also used by readers without PyRoki installed."""

N_WAYPOINTS = 32
SOURCE_DT = 0.15  # seconds between source waypoints, before retiming
VELOCITY_CAP = 2.0  # rad/s
ACCELERATION_CAP = 20.0  # rad/s²


def leg_grid():
    return {"waypoints_per_leg": N_WAYPOINTS, "source_dt": SOURCE_DT}


def baseline_clock():
    return {
        "method": "clamped-cubic-time-scaling-v1",
        "velocity_cap_rad_s": VELOCITY_CAP,
        "acceleration_cap_rad_s2": ACCELERATION_CAP,
    }
