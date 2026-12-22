"""Create occlusal views from measurements. Never smooth the numerical results."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from .analysis import height

COLORS = np.array([[21, 84, 191], [214, 39, 64], [0, 155, 135], [250, 151, 19]])


def panel(mesh, origin, step, n, maps, smooth):
    # Pad each coarse cell symmetrically about its sample position.
    factor = 5
    size = n * factor
    z = (
        height(mesh, origin - 2 * step / factor, step / factor, size)
        .reshape(size, size)
        .T
    )
    valid = np.isfinite(z)

    def blur(s):
        return gaussian_filter(np.where(valid, -z, 0), s) / np.maximum(
            gaussian_filter(valid.astype(float), s), 1e-8
        )

    a = blur(1)
    y, x = np.gradient(a, step / factor)
    shade = (0.86 + 0.34 * x + 0.35 * y) / np.sqrt(1 + x * x + y * y)
    bg = np.clip(142 + 100 * shade + 55 * (a - blur(12)), 60, 252)

    def alpha(m):
        r = m.reshape(n, n).T.repeat(factor, 0).repeat(factor, 1).astype(float)
        return np.clip((gaussian_filter(r, 1.9) - 0.5) * 5 + 0.5, 0, 1) if smooth else r

    m, p, l, q = [alpha(b) for b in maps]
    yy, xx = np.ogrid[:size, :size]
    stripe = (xx + yy) % 16 < 8
    rgb = bg[:, :, None].repeat(3, 2)
    # Penetration takes priority within each position. Alternate positions in overlap.
    weights = [
        (m - p) * (1 - l * (~stripe)),
        p * (1 - l * (~stripe)),
        (l - q) * (1 - m * stripe),
        q * (1 - m * stripe),
    ]
    for color, w in zip(COLORS, weights):
        rgb += w[:, :, None] * ((0.72 + bg[:, :, None] / 800) * color - bg[:, :, None])
    rgb[~valid] = 255
    return Image.fromarray(rgb.clip(0, 255).astype("uint8"))


def render(panels, dest, step, n):
    width = 800
    image = Image.new("RGB", (width * len(panels), 960), "white")
    d = ImageDraw.Draw(image)

    def label(x, y, text, size):
        d.text(
            (x, y),
            text,
            font=ImageFont.load_default(size=size),
            fill="#193550",
            anchor="mm",
        )

    for i, (name, im) in enumerate(panels):
        left = width * i
        image.paste(im.resize((width, width), Image.Resampling.LANCZOS), (left, 60))
        label(left + width // 2, 34, name, 31)
        length = 2 if n * step >= 5 else n * step / 4
        d.line(
            (left + 28, 840, left + 28 + width * length / (n * step), 840),
            fill="black",
            width=4,
        )
        label(left + 28 + width * length / (n * step) + 50, 840, f"{length:g} mm", 18)
    for i, name in enumerate(
        ["MIP contact", "MIP penetration", "LOP contact", "LOP penetration"]
    ):
        x = (i + 0.5) * image.width / 4
        d.rectangle((x - 24, 880, x + 24, 900), fill=tuple(map(int, COLORS[i])))
        label(x, 925, name, 20)
    image.save(dest, dpi=(300, 300))


def scatter(rows, dest):
    # XY projections of lower samples, independently for each position.
    image = Image.new("RGB", (1600, 910), "white")
    d = ImageDraw.Draw(image)
    pts = np.vstack([r[:, :2] for r in rows])
    center = (pts.max(0) + pts.min(0)) / 2
    scale = 720 / max(np.ptp(pts, axis=0).max(), 1e-6)
    for i, r in enumerate(rows):
        xy = (r[:, :2] - center) * scale + [400 + 800 * i, 440]
        for mask, color, radius in [
            (np.ones(len(r), bool), "#CDD4D9", 1),
            (r[:, 5] > 0, tuple(map(int, COLORS[2 * i])), 3),
            (r[:, 6] > 0, tuple(map(int, COLORS[2 * i + 1])), 3),
        ]:
            for x, y in xy[mask]:
                d.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        for y, text, col in [
            (38, ["MIP", "LOP"][i], "black"),
            (850, "Contact", tuple(map(int, COLORS[2 * i]))),
            (884, "Penetration", tuple(map(int, COLORS[2 * i + 1]))),
        ]:
            d.text(
                (400 + 800 * i, y),
                text,
                font=ImageFont.load_default(size=25),
                anchor="mm",
                fill=col,
            )
    image.save(dest)
