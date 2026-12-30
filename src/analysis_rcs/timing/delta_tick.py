def calculate_delta_system_tick(system_tick_previous: float, system_tick_next: float) -> float:
    """Port of calculateDeltaSystemTick.m — circular 16-bit tick delta."""
    return (system_tick_next + (2**16) - system_tick_previous) % (2**16)
