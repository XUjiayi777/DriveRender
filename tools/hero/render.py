"""Render a CARLA capture as a rear-oblique point cloud with a folded RGB projection."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from numba import njit
from PIL import Image

# The writer packs visible LiDAR first, then the road samples from observer RGB-D.
POINT = np.dtype([("xyz", "<i2", 3), ("rgb", "u1", 3)])
YELLOW = np.array([0, 255, 255], dtype=np.float32)  # OpenCV BGR
LUMA = np.array([0.114, 0.587, 0.299], dtype=np.float32)


def smoothstep(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def blend(back, front, alpha):
    return back + (front - back) * alpha[..., None]


def project(points, intrinsics):
    return points[..., :2] / points[..., 2:3] * intrinsics[:2] + intrinsics[2:]


def transform(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def read_image(path, flag=cv2.IMREAD_COLOR):
    image = cv2.imread(str(path), flag)
    if image is None:
        raise FileNotFoundError(path)
    return image


def pixel_grid(height, width, intrinsics):
    y, x = np.mgrid[:height, :width].astype(np.float32)
    fx, fy, cx, cy = intrinsics
    return np.stack(((x - cx) / fx, (y - cy) / fy, np.ones_like(x)), axis=-1)


class Headlight:
    """A bumper-mounted beam bounded by a downward cone and its road receiver."""

    def __init__(
        self,
        position,
        eye,
        rays,
        ray_length,
        view_pose,
        intrinsics,
        wall_x,
        ground_z,
        floor_xyz,
        floor_mask,
        density,
    ):
        self.position = position
        self.view_position = transform(position, view_pose)
        self.pixel = project(self.view_position[None], intrinsics)[0]
        h, w = floor_mask.shape
        y, x = np.ogrid[:h, :w]
        self.pupil = np.exp(
            -0.5 * (((x - self.pixel[0]) / 4) ** 2 + ((y - self.pixel[1]) / 3) ** 2)
        )
        self.pupil = (0.88 * self.pupil).astype(np.float32)
        self.density = density
        forward_range = wall_x - position[0]
        height = position[2] - ground_z
        if forward_range <= 0 or height <= 0:
            raise ValueError("The road receiver must be ahead of and below the headlights")
        outward = np.sign(position[1]) * np.tan(np.deg2rad(5.0))
        # The shallowest ray reaches the ground at the foot of the wall.
        top_pitch = height / forward_range
        bottom_pitch = np.tan(np.deg2rad(24.0))
        if top_pitch >= bottom_pitch:
            raise ValueError("Wall distance is too short for the 24-degree downward light beams")
        outer_width = np.tan(np.deg2rad(24.0))
        near = np.zeros((h, w), dtype=np.float32)
        far = np.full_like(near, np.inf)
        offset = eye - position
        # Each n points inwards. The four side planes pass through the light.
        normals = np.array(
            [
                [outer_width + outward, -1, 0],
                [outer_width - outward, 1, 0],
                [-top_pitch, 0, -1],
                [bottom_pitch, 0, 1],
            ],
            dtype=np.float32,
        )
        for normal in normals:
            Geometry.clip_half_space(near, far, offset @ normal, rays @ normal)
        Geometry.clip_half_space(near, far, eye[2] - ground_z, rays[..., 2])
        self.active = np.where((far > near) & np.isfinite(far))
        self.near = near[self.active]
        self.step = (far[self.active] - self.near) / 16
        self.sample = np.arange(16, dtype=np.float32)[None, :]
        t = self.near[:, None] + self.step[:, None] * (self.sample + 0.5)
        r = rays[self.active]
        dx = offset[0] + r[:, 0, None] * t
        dy = offset[1] + r[:, 1, None] * t
        dz = offset[2] + r[:, 2, None] * t
        lateral = (dy / np.maximum(dx, 1e-5) - outward) / outer_width
        pitch = -dz / np.maximum(dx, 1e-5)
        horizontal_fade = np.maximum(0, 1 - lateral**2) ** 1.8
        vertical_fade = smoothstep((pitch - top_pitch) / 0.085) * smoothstep(
            (bottom_pitch - pitch) / 0.16
        )
        # Travel fraction along a particular ray normalized by its first road hit.
        fraction = np.clip(-dz / height, 0, 1)
        self.tau = (
            (1 - fraction) ** 1.6
            * horizontal_fade
            * vertical_fade
            * (self.step * ray_length[self.active] * density)[:, None]
        )
        self.total = self.tau.sum(axis=1)

        # Broad, soft incident light on the horizontal receiver only. Directional
        # gain is smooth at all four boundaries and rolls off in road distance.
        delta = floor_xyz - position
        distance = np.maximum(delta[..., 0], 0.001)
        lateral = (delta[..., 1] / distance - outward) / outer_width
        pitch = height / distance
        self.road = (
            (np.maximum(0, 1 - lateral**2) ** 1.65)
            * smoothstep((pitch - top_pitch) / 0.060)
            * smoothstep((bottom_pitch - pitch) / 0.17)
            * np.exp(-0.07 * distance)
            * floor_mask
        ).astype(np.float32)

    def opacity(self, surface, point_z, point_alpha, car_z, car_alpha):
        active = self.active

        def transmission(stop):
            samples = (stop - self.near) / self.step
            coverage = np.clip(samples[:, None] - self.sample, 0, 1)
            return np.exp(-(self.tau * coverage).sum(axis=1))

        clear = np.exp(-self.total)
        opaque_z = np.minimum(point_z[active], surface[active])
        through_points = clear + (transmission(opaque_z) - clear) * point_alpha[active]
        through_car = transmission(np.minimum(car_z[active], surface[active]))
        result = np.zeros_like(surface)
        result[active] = 1 - (through_points + (through_car - through_points) * car_alpha[active])
        # A hidden lamp cannot leave a displaced halo outside the car silhouette.
        px, py = np.rint(self.pixel).astype(int)
        inside = 0 <= px < result.shape[1] and 0 <= py < result.shape[0]
        if inside and car_z[py, px] >= self.view_position[2] - 0.04 and self.density > 0:
            local = 1 - car_alpha * (car_z < self.view_position[2] - 0.04)
            local *= 1 - point_alpha * (point_z < self.view_position[2] - 0.04)
            result += self.pupil * local * (1 - result)
        return result


class Geometry:
    """Static observer rays, front-camera frustum and two orthogonal surfaces."""

    def __init__(self, capture, wall_distance, ground_height, feather, beam_density):
        with np.load(capture / "calib.npz") as calib:
            self.view_k = calib["view_k"].astype(np.float32)
            front_k = calib["front_k"].astype(np.float32)
            front_to_view = calib["front_to_view"].astype(np.float32)
            ego_to_view = calib["ego_to_view"].astype(np.float32)
        self.height, self.width = read_image(next((capture / "rgb").glob("*.jpg"))).shape[:2]
        fh, fw = read_image(next((capture / "front").glob("*.jpg"))).shape[:2]
        self.view_to_ego = np.linalg.inv(ego_to_view)
        front_to_ego = self.view_to_ego @ front_to_view
        self.camera = front_to_ego[:3, 3]
        self.forward = front_to_ego[:2, 2].copy()
        self.forward /= np.linalg.norm(self.forward)
        # The angular support is measured in a top-down view at the center row.
        side_rays = np.array(
            [[-front_k[2] / front_k[0], 0, 1], [(fw - front_k[2]) / front_k[0], 0, 1]],
            dtype=np.float32,
        )
        sides = side_rays @ front_to_ego[:3, :3].T
        self.half_fov = np.arccos(
            np.clip((sides[:, :2] @ self.forward) / np.linalg.norm(sides[:, :2], axis=1), -1, 1)
        ).max()
        shape = (self.height, self.width)
        rays = pixel_grid(*shape, self.view_k)
        self.ego_rays = rays @ self.view_to_ego[:3, :3].T
        eye = self.view_to_ego[:3, 3]
        view_to_front = np.linalg.inv(front_to_view)
        front_eye = view_to_front[:3, 3]
        front_rays = rays @ view_to_front[:3, :3].T
        front_height = self.camera[2] - ground_height
        if front_height <= 0:
            raise ValueError("Ground height must be below the front camera")
        # s=1 at the first fold intersection along a ray from the front camera.
        # These two coordinates are affine in observer z and coincide at the seam.
        wall_bias = float((eye[:2] - self.camera[:2]) @ self.forward / wall_distance)
        wall_rate = (self.ego_rays[..., :2] @ self.forward) / wall_distance
        floor_bias = float((self.camera[2] - eye[2]) / front_height)
        floor_rate = -self.ego_rays[..., 2] / front_height
        self.depth = np.full(shape, np.inf, dtype=np.float32)
        self.xmap = np.zeros(shape, dtype=np.float32)
        self.ymap = np.zeros(shape, dtype=np.float32)
        self.floor = np.zeros(shape, dtype=np.bool_)
        for is_floor, bias, rate, other_bias, other_rate in (
            (False, wall_bias, wall_rate, floor_bias, floor_rate),
            (True, floor_bias, floor_rate, wall_bias, wall_rate),
        ):
            z = np.divide(1 - bias, rate, out=np.zeros_like(rate), where=abs(rate) > 1e-8)
            front_xyz = front_eye + z[..., None] * front_rays
            uv = project(front_xyz, front_k)
            valid = (
                (z > 0)
                & (z < self.depth)
                & (front_xyz[..., 2] > 0)
                & (other_bias + other_rate * z <= 1 + 1e-5)
                & (uv[..., 0] >= -0.5)
                & (uv[..., 0] <= fw - 0.5)
                & (uv[..., 1] >= -0.5)
                & (uv[..., 1] <= fh - 0.5)
            )
            self.depth[valid] = z[valid]
            self.xmap[valid], self.ymap[valid] = uv[valid].T
            self.floor[valid] = is_floor
        # Feather in source-camera coordinates, including the close edge on the
        # ground. The internal fold is not a texture boundary.
        margin = np.minimum.reduce(
            (
                (self.xmap + 0.5) / fw,
                (fw - 0.5 - self.xmap) / fw,
                (self.ymap + 0.5) / fh,
                (fh - 0.5 - self.ymap) / fh,
            )
        )
        self.alpha = smoothstep(margin / feather) * np.isfinite(self.depth)
        y, x = np.mgrid[: self.height, : self.width].astype(np.float32)
        floor_xyz = eye + self.ego_rays * np.where(self.floor, self.depth, 0)[..., None]
        # Ego coordinates are meters, +x forward, +y left, +z up.
        # CARLA low-beam on/off differencing with frontal depth backprojection
        # locates the MINI's two upper headlamps in its local coordinates.
        positions = np.array([[1.775, 0.807, 0.869], [1.775, -0.807, 0.869]], dtype=np.float32)
        self.lamps = [
            Headlight(
                p,
                eye,
                self.ego_rays,
                np.linalg.norm(rays, axis=2),
                ego_to_view,
                self.view_k,
                self.camera[0] + wall_distance,
                ground_height,
                floor_xyz,
                self.floor,
                beam_density,
            )
            for p in positions
        ]
        self.incident = -np.expm1(-1.10 * beam_density * (self.lamps[0].road + self.lamps[1].road))
        # When real ego depth isn't available, intersect the camera rays with the
        # measured MINI bounding box inside the recorded, exact instance mask.
        body_near = np.zeros(shape, dtype=np.float32)
        body_far = np.full_like(body_near, np.inf)
        for axis, (low, high) in enumerate([(-2.31, 2.242), (-1.048, 1.048), (0.002, 1.774)]):
            self.clip_half_space(body_near, body_far, eye[axis] - low, self.ego_rays[..., axis])
            self.clip_half_space(body_near, body_far, high - eye[axis], -self.ego_rays[..., axis])
        self.approx_car_depth = np.where(
            body_near < body_far, body_near, np.linalg.norm(eye)
        ).astype(np.float32)
        edge_x = smoothstep((x + 15) / 95) * smoothstep((self.width - x + 15) / 85)
        edge_y = smoothstep((y + 17) / 100) * smoothstep((self.height - y + 14) / 95)
        self.frame_fade = edge_x * edge_y
        ground_t = -eye[2] / np.minimum(-0.001, self.ego_rays[..., 2])
        ground_xy = self.ego_rays[..., :2] * ground_t[..., None] + eye[:2]
        self.road_blend = 1 - smoothstep((np.linalg.norm(ground_xy, axis=2) - 3.5) / 2.75)
        self.road_blend *= self.ego_rays[..., 2] < -0.015
        car = np.array(
            [[-2.2, -0.92, 0.03], [-2.2, 0.92, 0.03], [2.18, 0.92, 0.03], [2.18, -0.92, 0.03]],
            dtype=np.float32,
        )
        footprint = project(transform(car, ego_to_view), self.view_k)
        shadow = np.zeros(shape, dtype=np.uint8)
        cv2.fillConvexPoly(shadow, footprint.round().astype(np.int32), 255)
        self.shadow = cv2.GaussianBlur(shadow, (0, 0), 9).astype(np.float32) / 255

    @staticmethod
    def clip_half_space(near, far, intercept, slope):
        crossing = np.divide(-intercept, slope, out=np.zeros_like(slope), where=abs(slope) > 1e-9)
        np.maximum(near, crossing, out=near, where=slope > 1e-9)
        np.minimum(far, crossing, out=far, where=slope < -1e-9)
        if intercept < 0:
            far[np.abs(slope) <= 1e-9] = -1

    def azimuth(self, ego_xyz):
        offset = ego_xyz[:, :2] - self.camera[:2]
        forward = offset @ self.forward
        lateral = offset[:, 0] * self.forward[1] - offset[:, 1] * self.forward[0]
        return np.degrees(np.arctan2(np.abs(lateral), forward))

    def illuminate(self, image, zbuffer, coverage, car_z, car_alpha):
        a, b = [
            lamp.opacity(self.depth, zbuffer, coverage, car_z, car_alpha) for lamp in self.lamps
        ]
        opacity = a + b - a * b
        return blend(image, YELLOW, opacity), opacity


def sampling_pattern(ego_xyz, pixels, lidar_count):
    """Continuous deterministic noise on sensor rays and sampled road pixels."""
    lidar = ego_xyz[:lidar_count].copy()
    lidar[:, 2] -= 2.25
    azimuth = (np.arctan2(lidar[:, 1], lidar[:, 0]) + np.pi) * 1562 / (2 * np.pi)
    elevation = (
        (np.degrees(np.arctan2(lidar[:, 2], np.linalg.norm(lidar[:, :2], axis=1))) + 31) * 255 / 78
    )
    u = np.r_[azimuth, pixels[lidar_count:, 0] / 4]
    v = np.r_[elevation, pixels[lidar_count:, 1] / 4]
    a, b = np.floor(u), np.floor(v)
    fu, fv = smoothstep(u - a), smoothstep(v - b)

    def field(i, j):
        keys = (a + i).astype(np.uint32) + (b + j).astype(np.uint32) * 65536
        keys ^= keys >> 16
        keys *= np.uint32(0x7FEB352D)
        keys ^= keys >> 15
        keys *= np.uint32(0x846CA68B)
        keys ^= keys >> 16
        return keys.astype(np.float32) / np.float32(2**32)

    lo = field(0, 0) * (1 - fu) + field(1, 0) * fu
    hi = field(0, 1) * (1 - fu) + field(1, 1) * fu
    return lo * (1 - fv) + hi * fv


@njit
def rasterize(pixels, z, colors, weight, lidar_count, surface):
    """Depth-tested antialiased splats with per-pixel coverage for compositing."""
    height, width = surface.shape
    back = np.full((height, width, 3), 255, dtype=np.float32)
    road = back.copy()
    front = np.zeros_like(back)
    front_alpha = np.zeros((height, width), dtype=np.float32)
    zbuffer = np.full((height, width), np.inf, dtype=np.float32)
    coverage = np.zeros_like(front_alpha)
    for i in np.argsort(z)[::-1]:
        if weight[i] < 0.015:
            continue
        u, v = pixels[i]
        d = z[i]
        radius = 1.30 + min(0.48, 4 / d)
        px, py = int(u), int(v)
        for y in range(max(0, py - 2), min(height, py + 3)):
            for x in range(max(0, px - 2), min(width, px + 3)):
                delta = ((x + 0.5 - u) ** 2 + (y + 0.5 - v) ** 2) ** 0.5
                alpha = min(1.0, max(0.0, radius + 0.35 - delta)) * weight[i]
                if alpha <= 0.01:
                    continue
                transmission = 1 - alpha
                # Soft centimeter-scale tolerance suppresses flicker at contact
                # between quantized returns and the road projection.
                gap = surface[y, x] - d
                occ_alpha = alpha * min(1.0, max(0.0, (gap - 0.025) / 0.055))
                if surface[y, x] == np.inf:
                    occ_alpha = 0.0
                for c in range(3):
                    col = colors[i, c]
                    back[y, x, c] = back[y, x, c] * transmission + col * alpha
                    if i >= lidar_count:
                        road[y, x, c] = road[y, x, c] * transmission + col * alpha
                    if occ_alpha > 0:
                        front[y, x, c] = front[y, x, c] * (1 - occ_alpha) + col * occ_alpha
                front_alpha[y, x] += occ_alpha * (1 - front_alpha[y, x])
                if d < zbuffer[y, x] - 0.12:
                    coverage[y, x] = alpha
                else:
                    coverage[y, x] += alpha * (1 - coverage[y, x])
                zbuffer[y, x] = d
    return back, road, front, front_alpha, zbuffer, coverage


class Renderer:
    def __init__(self, args):
        self.capture = args.capture
        self.geometry = Geometry(
            args.capture, args.wall_distance, args.ground_height, args.feather, args.beam_density
        )
        counts = args.capture / "cloud-counts.json"
        self.counts = json.loads(counts.read_text()) if counts.exists() else None
        depth_template = args.ego_depth_template or (args.capture / "ego-depth-cm.png")
        self.template = self.geometry.approx_car_depth
        if depth_template.is_file():
            raw = read_image(depth_template, cv2.IMREAD_UNCHANGED)
            if raw.shape != self.template.shape or raw.dtype != np.uint16 or not raw.any():
                raise ValueError(
                    "Ego depth template must be a nonempty uint16 observer depth map in centimeters"
                )
            # Small silhouette changes between frames can leave the template a
            # few pixels short. Extend nearest measured z before masking each frame.
            _, labels = cv2.distanceTransformWithLabels(
                (raw == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
            )
            lut = np.zeros(labels.max() + 1, np.uint16)
            lut[labels[raw > 0]] = raw[raw > 0]
            self.template = lut[labels].astype(np.float32) * 0.01
        elif args.ego_depth_template:
            raise FileNotFoundError(depth_template)
        self.texture_curve = np.uint8(255 * (np.arange(256) / 255.0) ** 0.92)
        self.body_curve = np.uint8(255 * (np.arange(256) / 255.0) ** 0.95)

    def frame(self, index, diagnostics=False):
        name = f"{index:04d}"
        g = self.geometry
        cloud = np.fromfile(self.capture / "cloud" / (name + ".bin"), POINT)
        xyz = cloud["xyz"].astype(np.float32) * 0.01
        pixels = project(xyz, g.view_k)
        if self.counts is None:
            # Legacy buffers append RGB-D road samples in ascending raster rows
            # after the last spinning-LiDAR sweep wraps back up the image.
            wraps = np.flatnonzero(np.diff(pixels[:, 1]) < -12)
            if not len(wraps):
                raise ValueError("Point-source boundary missing; provide cloud-counts.json")
            lidar_count = int(wraps[-1]) + 1
        else:
            lidar_count = int(self.counts[index])
        ego_xyz = transform(xyz, g.view_to_ego)
        angle = g.azimuth(ego_xyz)
        half_fov = np.degrees(g.half_fov)
        density = 1 - 0.60 * smoothstep((angle - 0.62 * half_fov) / 108)
        opacity = 0.96 - 0.44 * smoothstep((angle - 0.82 * half_fov) / 113)
        saturation = 1 - 0.69 * smoothstep((angle - 0.46 * half_fov) / 121)
        ranks = sampling_pattern(ego_xyz, pixels, lidar_count)
        # A broad soft gate turns individual particles down continuously. Its
        # upper edge reaches full coverage at full density without switching.
        band = 0.22
        threshold = density + band * ((density - 0.40) / 0.60) ** 2
        keep = smoothstep((threshold - ranks + band) / (2 * band))
        weight = keep * opacity
        fill_radius = np.linalg.norm(ego_xyz[lidar_count:, :2], axis=1)
        weight[lidar_count:] *= 1 - smoothstep((fill_radius - 4.5) / 1.8)
        rgb = cloud["rgb"][:, ::-1].astype(np.float32)
        luma = rgb @ LUMA
        colors = luma[:, None] + (rgb - luma[:, None]) * saturation[:, None]
        # Normalize overlapping ground returns to reduce visible LiDAR scan rings
        # as the RGB-D blind-spot fill gives way to the original road samples.
        ix, iy = pixels.astype(np.int32).T
        near_ground = (
            (np.abs(ego_xyz[:, 2]) < 0.20)
            & (ix >= 0)
            & (ix < g.width)
            & (iy >= 0)
            & (iy < g.height)
        )
        near_ground[lidar_count:] = False
        hits = np.zeros_like(g.depth)
        np.add.at(hits, (iy[near_ground], ix[near_ground]), 1.0)
        crowd = cv2.GaussianBlur(hits, (0, 0), 5.0)[iy[near_ground], ix[near_ground]]
        radius = np.linalg.norm(ego_xyz[near_ground, :2], axis=1)
        local = 1 - smoothstep((radius - 4.0) / 7.0)
        weight[near_ground] *= 1 - local * (1 - 1 / np.sqrt(1 + 8 * crowd))
        back, road, front, occ, zbuffer, coverage = rasterize(
            pixels, xyz[:, 2], colors, weight, lidar_count, g.depth
        )
        body = read_image(self.capture / "rgb" / (name + ".jpg"))
        # Restore measured road underneath the LiDAR blind region. Restrict
        # the low-frequency shaded layer to sampled RGB-D road pixels.
        road_xy = pixels[lidar_count:].astype(np.int32)
        in_view = (
            (road_xy[:, 0] >= 0)
            & (road_xy[:, 0] < g.width)
            & (road_xy[:, 1] >= 0)
            & (road_xy[:, 1] < g.height)
        )
        road_xy = road_xy[in_view]
        samples = np.zeros_like(g.depth)
        samples[road_xy[:, 1], road_xy[:, 0]] = 1
        road_support = cv2.GaussianBlur(cv2.dilate(samples, np.ones((9, 9), np.uint8)), (0, 0), 2)
        asphalt = body.astype(np.float32)
        gray = asphalt @ LUMA
        asphalt = gray[..., None] + (asphalt - gray[..., None]) * 0.35
        road = blend(road, asphalt, road_support * 0.17)
        back = blend(back, road, g.road_blend * road_support)
        back = blend(np.full(3, 255, dtype=np.float32), back, g.frame_fade)
        back = blend(back, np.array([79, 71, 59], dtype=np.float32), g.shadow * 0.34)

        texture = read_image(self.capture / "front" / (name + ".jpg"))
        texture = cv2.LUT(texture, self.texture_curve)
        hsv = cv2.cvtColor(texture, cv2.COLOR_BGR2HSV)
        hsv[..., 1] = np.clip(hsv[..., 1].astype(np.float32) * 1.48 + 2, 0, 255)
        texture = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        panel = cv2.remap(
            texture, g.xmap, g.ymap, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ).astype(np.float32)
        panel *= 1 - 0.11 * g.floor[..., None]
        panel = blend(panel, np.array([10, 222, 255], dtype=np.float32), g.incident)
        # A foreground splat covers the texture only where it is closer to the
        # observer than this exact wall/floor pixel. Fractional coverage preserves
        # the antialiased edge of a point even at a feathered texture boundary.
        with_front = front + panel * (1 - occ[..., None])
        image = blend(back, with_front, g.alpha)
        mask = read_image(self.capture / "mask" / (name + ".png"), cv2.IMREAD_GRAYSCALE)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise ValueError(f"Empty ego silhouette at frame {index}")
        cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], 0, 255, -1)
        car_alpha = cv2.GaussianBlur(mask, (3, 3), 0.62).astype(np.float32) / 255
        depth_path = self.capture / "depth" / (name + ".png")
        if depth_path.exists():
            measured = read_image(depth_path, cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.01
        else:
            measured = self.template
        car_z = np.where(mask != 0, measured, np.inf)
        car_alpha *= 1 - g.alpha * (car_z > g.depth + 0.03)
        image = blend(image, cv2.LUT(body, self.body_curve), car_alpha)
        image, beam_alpha = g.illuminate(image, zbuffer, coverage, car_z, car_alpha)
        if diagnostics:
            inner = g.alpha > 0.90
            incident_alpha = g.incident * g.alpha * (1 - occ) * (1 - car_alpha)
            total_light = 1 - (1 - incident_alpha) * (1 - beam_alpha)
            lamps = []
            for lamp in g.lamps:
                x, y = np.rint(lamp.pixel).astype(int)
                lamps.append(
                    {
                        "xyz": lamp.position.tolist(),
                        "uv": lamp.pixel.tolist(),
                        "bulb_z_m": float(lamp.view_position[2]),
                        "visible_body_z_m": float(car_z[y, x])
                        if np.isfinite(car_z[y, x])
                        else None,
                    }
                )
            regions = {
                "horizontal": g.floor,
                "vertical": np.isfinite(g.depth) & (~g.floor),
                "outside": ~np.isfinite(g.depth),
            }
            fractions = {
                key: float(total_light[region].sum() / max(1e-8, total_light.sum()))
                for key, region in regions.items()
            }
            info = {
                "frame": index,
                "headlights": lamps,
                "light_fraction": fractions,
                "max_body_light": float(total_light[car_alpha > 0.99].max()),
                "floor_light_p50_p90": np.percentile(total_light[g.floor], [50, 90]).tolist(),
                "points": len(xyz),
                "lidar_points": lidar_count,
                "core_beam_alpha_p50_p90": np.percentile(
                    beam_alpha[g.alpha > 0.99], [50, 90]
                ).tolist(),
                "core_texture_alpha_p50_p90": np.percentile(g.alpha[inner], [50, 90]).tolist(),
                "foreground_covered_pixels": int(np.sum(inner & (occ > 0.15))),
                "foreground_non_ground_points": 0,
            }
            x, y = pixels.astype(np.int32).T
            valid = (x >= 0) & (y >= 0) & (x < g.width) & (y < g.height) & (ego_xyz[:, 2] > 0.35)
            x, y = x[valid], y[valid]
            info["foreground_non_ground_points"] = int(
                np.sum(inner[y, x] & (xyz[valid, 2] < g.depth[y, x] - 0.12))
            )
            print(json.dumps(info), flush=True)
        return np.clip(image, 0, 255).astype(np.uint8)


def encode(args, renderer):
    start, count = args.loop_start, args.frames
    if not start <= args.poster_frame < start + count:
        raise ValueError("Poster frame must lie inside the loop")
    dissolve = min(round(0.6 * args.fps), start, count // 3)
    rotated = args.poster_frame - start
    g = renderer.geometry
    # Publish both files only after the encoder returns successfully.
    with TemporaryDirectory(prefix=".encoding-", dir=args.output) as directory:
        stage = Path(directory)
        video = stage / "driverender-hero.mp4"
        poster = stage / "driverender-hero.webp"
        size = f"{g.width}x{g.height}"
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr24",
            "-video_size",
            size,
            "-framerate",
            str(args.fps),
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            "scale=1120:-2:flags=lanczos",
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "24",
            "-threads",
            "6",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(video),
        ]
        encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for i in range(count):
                offset = (i + rotated) % count
                image = renderer.frame(start + offset)
                if offset >= count - dissolve:
                    k = offset - (count - dissolve)
                    t = smoothstep((k + 1) / dissolve)
                    lead = renderer.frame(start - dissolve + k)
                    image = cv2.addWeighted(image, 1 - t, lead, t, 0)
                if i == 0:
                    Image.fromarray(image[:, :, ::-1]).save(poster, quality=89, method=6)
                encoder.stdin.write(image.tobytes())
                if i % 30 == 0:
                    print(f"Encoded {i + 1}/{count}", flush=True)
        finally:
            encoder.stdin.close()
            status = encoder.wait()
        if status:
            raise RuntimeError(f"FFmpeg exited with status {status}")
        video.replace(args.output / video.name)
        poster.replace(args.output / poster.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True, help="Input capture directory")
    parser.add_argument("--output", type=Path, required=True, help="Output asset directory")
    parser.add_argument("--preview-frame", type=int, nargs="+", help="Render individual JPEGs only")
    parser.add_argument(
        "--wall-distance", type=float, default=8.2, help="Meters ahead of front camera"
    )
    parser.add_argument(
        "--ground-height", type=float, default=0.025, help="Meters above ego ground origin"
    )
    parser.add_argument(
        "--feather",
        type=float,
        default=0.09,
        help="Outer feather width as a fraction of source dimensions",
    )
    parser.add_argument(
        "--beam-density",
        type=float,
        default=0.55,
        help="Near-apex optical extinction, in inverse meters",
    )
    parser.add_argument("--loop-start", type=int, default=50)
    parser.add_argument("--poster-frame", type=int, default=175)
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument(
        "--ego-depth-template",
        type=Path,
        help="Optional uint16 centimeter ego depth, at the same observer pose and resolution",
    )
    args = parser.parse_args()
    if (
        args.wall_distance <= 0
        or args.beam_density < 0
        or not 0 < args.feather < 0.5
        or min(args.fps, args.frames) <= 0
    ):
        parser.error("Positive distance, frame count and FPS, and a feather in (0,.5) are required")
    if args.loop_start < 0 or any(index < 0 for index in args.preview_frame or []):
        parser.error("Frame indices must be nonnegative")
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    renderer = Renderer(args)
    if args.preview_frame:
        for index in args.preview_frame:
            image = renderer.frame(index, diagnostics=True)
            path = args.output / f"preview-{index}.jpg"
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                raise OSError(f"Could not write {path}")
    else:
        encode(args, renderer)


if __name__ == "__main__":
    main()
