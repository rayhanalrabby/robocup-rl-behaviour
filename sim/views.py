"""Camera views for the live viewer: press a number key to jump to a view, then drag as usual."""
from math import radians, tan

FIELD_OF_VIEW = 45  # degrees, MuJoCo default
TURF_LENGTH, TURF_WIDTH = 17.0, 11.0  # m, up to the edge of the turf

# Seen from above: middle of the picture, area to fit (across, down), direction that points up
TOP = {
    "1": ("whole field", (0.0, 0.0), (TURF_LENGTH, TURF_WIDTH), 90),
    "2": ("left half, goal at the top", (-4.25, 0.0), (TURF_WIDTH, TURF_LENGTH / 2), 180),
    "3": ("right half, goal at the top", (4.25, 0.0), (TURF_WIDTH, TURF_LENGTH / 2), 0),
    "4": ("midfield", (0.0, 0.0), (8.0, 5.2), 90),
}
# Seen at an angle: point looked at, distance, azimuth, elevation
ANGLED = {
    "5": ("left goal", (-6.0, 0.0, 0.5), 5.0, 150, -20),
    "6": ("right goal", (6.0, 0.0, 0.5), 5.0, 30, -20),
    "7": ("goalkeeper close up", (-6.7, -0.1, 0.5), 2.6, 150, -15),
    "8": ("from behind the left goal", (-4.6, 0.0, 0.3), 6.0, 0, -25),
    "9": ("pass and shot", (-4.9, -0.1, 0.35), 5.6, 150, -17),
}
NAMES = {key: view[0] for key, view in {**TOP, **ANGLED}.items()}


def set_view(camera, key, aspect=1.6):
    """Point the camera. Top views fill the picture: no empty space, so one direction may be cropped a little."""
    if key in TOP:
        _, (x, y), (across, down), azimuth = TOP[key]
        camera.lookat[:] = [x, y, 0.0]
        camera.distance = min(down, across / aspect) / 2 / tan(radians(FIELD_OF_VIEW / 2))
        camera.azimuth, camera.elevation = azimuth, -90
    else:
        _, point, camera.distance, camera.azimuth, camera.elevation = ANGLED[key]
        camera.lookat[:] = point


class ViewKeys:
    """Number keys for the viewer. MuJoCo also uses 0 to 5 to hide shapes, so keep() undoes that."""

    def __init__(self, hidden_groups=()):
        self.pressed, self.hidden = None, hidden_groups
        print("Views: " + ", ".join(f"{key} = {name}" for key, name in NAMES.items()))

    def __call__(self, keycode):
        key = chr(keycode - 272) if 320 <= keycode <= 329 else chr(keycode) if keycode < 128 else ""  # 320 to 329 is the number pad
        if key in NAMES:
            self.pressed = key

    def keep(self, viewer):
        for group in range(6):
            viewer.opt.geomgroup[group] = 0 if group in self.hidden or group > 2 else 1
        if self.pressed:
            box = getattr(viewer, "viewport", None)
            aspect = box.width / box.height if box and box.height else 1.6
            set_view(viewer.cam, self.pressed, aspect)
            self.pressed = None
