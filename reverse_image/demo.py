"""Original fictional travel prints. All fixtures are generated in memory."""
from io import BytesIO
from random import Random

from PIL import Image, ImageDraw


def print_scene(seed):
    rng = Random(seed)
    scene = Image.new("RGB", (960, 640), "#ffd9a0")
    pen = ImageDraw.Draw(scene)
    pen.ellipse((480, 55, 780, 355), "#ff6042")
    for j, color in enumerate(["#ff9d62", "#c55c47", "#473e59"]):
        ridge = [(x, 240 + 65*j - rng.randint(0, 110)) for x in range(0, 1000, 60)]
        pen.polygon(ridge + [(960, 440), (0, 440)], color)
    pen.rectangle((0, 410, 960, 640), "#0b8294")
    for _ in range(260):
        x, y = rng.randrange(960), rng.randrange(410, 640)
        pen.line((x, y, x+rng.randrange(5, 72), y),
                 rng.choice(["#10425a", "#61bcb4", "#ffd290"]), rng.randint(1, 4))
    for _ in range(44):
        x, y = rng.randrange(480), rng.randrange(345, 443)
        h, w = rng.randrange(40, 150), rng.randrange(35, 91)
        pen.rectangle((x, y-h, x+w, y), rng.choice(["#ff8251", "#ffce83", "#bf4641"]))
        pen.polygon([(x-4, y-h), (x+w//2, y-h-25), (x+w+4, y-h)], "#102f47")
        for a in range(x+8, x+w-8, 17):
            for b in range(y-h+10, y-10, 24):
                pen.rectangle((a, b, a+7, b+13), rng.choice(["#113a51", "#fff0bf"]))
    pen.polygon([(0, 439), (478, 402), (610, 475), (0, 517)], "#102f47")
    x = rng.randint(280, 409)
    pen.polygon([(x-51, 421), (x-27, 136), (x+27, 136), (x+51, 421)], "#fff6cb")
    for j in range(3):
        y, w = 163+j*89, 30+j*7
        pen.polygon([(x-w, y), (x+w, y), (x+w+3, y+42), (x-w-3, y+42)], "#dd392c")
    pen.rectangle((x-39, 92, x+39, 143), "#102f47")
    pen.rectangle((x-22, 99, x+22, 128), "#ffbc51")
    pen.polygon([(x-50, 92), (x, 51), (x+50, 92)], "#102f47")
    for _ in range(13):
        x, y = rng.randrange(475, 910), rng.randrange(55, 250)
        pen.line([(x-13,y-6), (x,y), (x+11,y-9)], "#102f47", 4)
    return scene


def encode(image, fmt="PNG"):
    out = BytesIO()
    image.save(out, format=fmt, quality=69)
    return out.getvalue()


def samples():
    full = print_scene(7)
    crop = full.crop((167, 61, 671, 481)).resize((378, 315))
    return encode(crop, "JPEG"), {"east.png": encode(print_scene(23)), "west.png": encode(full)}
