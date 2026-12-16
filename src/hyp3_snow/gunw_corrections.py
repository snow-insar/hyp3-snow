"""Remove the ionosphere and troposphere phase screens that a NISAR GUNW carries from its unwrapped phase."""


def remove_ionosphere(phase, gunw):
    """Subtract the GUNW's ionosphere phase screen [radians] from `phase`, both on the ('y', 'x') grid."""
    return phase - gunw.ionosphere


def remove_troposphere(phase, gunw, elevation):
    """Subtract the GUNW's hydrostatic and wet troposphere phase screens [radians] from `phase`.

    `elevation` [meters] is on the ('y', 'x') grid of `phase`. Pixels outside the GUNW's radar grid become NaN.
    """
    # Troposphere at each pixel: the radar grid cubes sampled at the pixel's position and elevation
    at_surface = {'radar_height': elevation, 'radar_y': elevation.y, 'radar_x': elevation.x}
    troposphere = gunw.troposphere_hydrostatic.interp(at_surface) + gunw.troposphere_wet.interp(at_surface)
    return phase - troposphere.values
