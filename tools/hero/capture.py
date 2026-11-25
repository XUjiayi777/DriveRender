"""Record synchronized views and geometry for the DriveRender project-page hero."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from queue import Queue

import numpy as np

# (width, height, horizontal field of view in degrees)
OBSERVER = (1280, 800, 66)
FRONT = (960, 720, 74)
# CARLA 1.0 semantic labels
ROAD, PEDESTRIAN, CAR = 1, 12, 14


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fsd-root",
        required=True,
        type=Path,
        help="Path to the fsd checkout containing data/carla",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New output directory for the entire record"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Dedicated CARLA 1.0 server")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--tm-port", type=int, default=2010, help="Traffic Manager port")
    parser.add_argument("--map", default="Town10HD_Opt", help="Installed CARLA map name")
    parser.add_argument(
        "--spawn-point",
        type=int,
        default=148,
        help="Map spawn-point index, or -1 for a seeded choice",
    )
    parser.add_argument("--seed", type=int, default=573004793)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=45, help="Simulation ticks before recording")
    parser.add_argument("--vehicles", type=int, default=35, help="Requested background vehicles")
    parser.add_argument("--walkers", type=int, default=24, help="Requested pedestrians")
    args = parser.parse_args()
    if min(args.fps, args.frames) < 1 or min(args.vehicles, args.walkers, args.warmup) < 0:
        parser.error("fps and frames must be positive; actor counts and warmup must be nonnegative")
    if not (args.fsd_root / "data/carla/carla_chase.py").is_file():
        parser.error("--fsd-root must contain data/carla/carla_chase.py")
    return args


def attach_rig(world, ego, sensors, inbox, fps):
    import carla
    from data.carla import carla_chase as chase

    observer = carla.Transform(carla.Location(-8, 4.6, 3.8), carla.Rotation(pitch=-10.9, yaw=-24.5))
    front = carla.Transform(carla.Location(1.65, 0, 1.68), carla.Rotation(pitch=-5))
    cameras = [
        ("observer", observer, "rgb", OBSERVER),
        ("mask", observer, "instance_segmentation", OBSERVER),
        ("depth", observer, "depth", OBSERVER),
        ("front", front, "rgb", FRONT),
        ("road", front, "semantic_segmentation", FRONT),
    ]
    for key, transform, kind, (width, height, fov) in cameras:
        attrs = {
            "image_size_x": width,
            "image_size_y": height,
            "fov": fov,
            "sensor_tick": 0,
            "lens_k": 0,
            "lens_kcube": 0,
            "lens_circle_multiplier": 0,
            "use_ray_tracing": "false",
            "enable_dlss": "false",
        }
        chase.spawn_sensor(
            world, ego, sensors, inbox, transform, key, "sensor.camera." + kind, attrs
        )
    lidar = carla.Transform(carla.Location(z=2.25))
    attrs = {
        "sensor_tick": 0,
        "rotation_frequency": fps,
        "range": 95,
        "channels": 256,
        "points_per_second": 6_000_000,
        "upper_fov": 47,
        "lower_fov": -31,
    }
    chase.spawn_sensor(
        world, ego, sensors, inbox, lidar, "lidar", "sensor.lidar.ray_cast_semantic", attrs
    )
    return {key for key, *_ in cameras} | {"lidar"}


def image_data(sensor):
    return np.frombuffer(sensor.raw_data, np.uint8).reshape(sensor.height, sensor.width, 4)[
        :, :, :3
    ]


def transform_points(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def decode_depth(sensor):
    # CARLA encodes pinhole Z in metres as a little-endian 24-bit RGB value.
    b, g, r = image_data(sensor).astype("f4").transpose(2, 0, 1)
    return (r + 256 * g + 65536 * b) * (1000 / 16777215)


def unproject(x, y, depth, intrinsics):
    fx, fy, cx, cy = intrinsics
    return np.stack(((x + 0.5 - cx) * depth / fx, (y + 0.5 - cy) * depth / fy, depth), axis=-1)


def ego_mask(instance, depth, intrinsics, view_to_ego, bounds):
    # Match segmented car instances to the known 3D ego bounding box. CARLA's
    # instance color can vary independently of the actor ID across server builds.
    y, x = np.nonzero((instance[:, :, 2] == CAR) & (depth < 25))
    xyz = transform_points(unproject(x, y, depth[y, x], intrinsics), view_to_ego)
    lower, upper = bounds
    inside = ((xyz >= lower - 0.15) & (xyz <= upper + 0.15)).all(axis=1)
    if not inside.any():
        raise RuntimeError("No observer car instance overlaps the ego bounding box")
    ids = instance[:, :, 0].astype(np.uint16) + 256 * instance[:, :, 1].astype(np.uint16)
    ego_instance = np.bincount(ids[y[inside], x[inside]]).argmax()
    return ((instance[:, :, 2] == CAR) & (ids == ego_instance)).astype(np.uint8) * 255


def visible_scan(scan, ego_id, lidar_to_view, depth, view, intrinsics):
    from data.carla.processed_cloud import pack_xyz_rgb

    xyz = scan["xyz"].copy()
    xyz[:, 1] *= -1  # CARLA LiDAR native coordinates to forward/left/up
    points = transform_points(xyz, lidar_to_view.astype("f4"))
    indices = np.flatnonzero((points[:, 2] > 1) & (scan["actor_id"] != ego_id))
    points = points[indices]
    uv = points[:, :2] / points[:, 2:] * intrinsics[:2] + intrinsics[2:]
    h, w = depth.shape
    on_screen = ((uv >= 0) & (uv < [w, h])).all(axis=1)
    indices, points = indices[on_screen], points[on_screen]
    x, y = uv[on_screen].astype(np.int32).T
    visible = abs(depth[y, x] - points[:, 2]) < np.maximum(0.45, points[:, 2] * 0.04)
    records = pack_xyz_rgb(points[visible], view[y[visible], x[visible], ::-1])
    return records, indices[visible]


def sample_road(view, instance, depth, intrinsics, view_to_ego):
    from data.carla.processed_cloud import pack_xyz_rgb

    # Deterministic stratified samples fill the roof LiDAR's near-field blind spot.
    h, w = depth.shape
    sy, sx = np.mgrid[:h:4, :w:4]
    x = np.minimum(sx + ((sx * 37 + sy * 43) % 79) % 4, w - 1)
    y = np.minimum(sy + ((sx * 17 + sy * 73) % 89) % 4, h - 1)
    points = unproject(x, y, depth[y, x], intrinsics)
    ego_points = transform_points(points, view_to_ego)
    near = (ego_points[:, :, :2] ** 2).sum(axis=2) < 6.3**2
    on_road = near & (instance[y, x, 2] == ROAD) & (abs(ego_points[:, :, 2]) < 0.5)
    return pack_xyz_rgb(points[on_road], view[y[on_road], x[on_road], ::-1])


def record_frames(world, ego, inbox, keys, args, population, out):
    from data.carla import carla_chase as chase

    for name in ("rgb", "front", "mask", "depth", "cloud", "lidar"):
        (out / name).mkdir()
    front_k = chase.camera_intrinsics(*FRONT)
    view_k = chase.camera_intrinsics(*OBSERVER)
    vertices = np.array([[v.x, -v.y, v.z] for v in ego.bounding_box.get_local_vertices()])
    bounds = vertices.min(axis=0), vertices.max(axis=0)
    flip = chase.CARLA_TO_WORLD
    poses = defaultdict(list)
    counts, road_fractions = [], []
    visible_cars, visible_people = set(), set()
    frames = chase.capture_frames(
        world, ego, inbox, keys, args, {"world_tick_s": 0}, population=population
    )
    for index, frame, stamp, ego_transform, sensors in frames:
        stem = f"{index:04d}"
        ego_pose = flip @ np.asarray(ego_transform.get_matrix()) @ flip
        view_pose = chase.camera_pose(sensors["observer"].transform)
        front_pose = chase.camera_pose(sensors["front"].transform)
        lidar_pose = flip @ np.asarray(sensors["lidar"].transform.get_matrix()) @ flip
        world_to_view = np.linalg.inv(view_pose)
        ego_to_view = world_to_view @ ego_pose
        view_to_ego = np.linalg.inv(ego_to_view)
        if index == 0:
            np.savez(
                out / "calib.npz",
                front_k=front_k,
                view_k=view_k,
                front_to_view=world_to_view @ front_pose,
                ego_to_view=ego_to_view,
            )
        for name, value in (
            ("frame", frame),
            ("time", stamp),
            ("ego", ego_pose),
            ("observer", view_pose),
            ("front", front_pose),
            ("lidar", lidar_pose),
        ):
            poses[name].append(value)

        view = image_data(sensors["observer"])
        depth = decode_depth(sensors["depth"])
        instance = image_data(sensors["mask"])
        body = ego_mask(instance, depth, view_k, view_to_ego, bounds)
        scan = np.frombuffer(sensors["lidar"].raw_data, dtype=chase.SEMANTIC_LIDAR_DTYPE)
        scan.tofile(
            out / "lidar" / f"{stem}.bin"
        )  # native CARLA axes; retains all returns/actor IDs/tags
        lidar, indices = visible_scan(scan, ego.id, world_to_view @ lidar_pose, depth, view, view_k)
        road = sample_road(view, instance, depth, view_k, view_to_ego)
        with (out / "cloud" / f"{stem}.bin").open("wb") as packed:
            lidar.tofile(packed)
            road.tofile(packed)
        counts.append(len(lidar))
        road_fractions.append(float((image_data(sensors["road"])[:, :, 2] == ROAD).mean()))
        visible = scan[indices]
        visible_cars.update(np.unique(visible["actor_id"][visible["semantic_tag"] == CAR]).tolist())
        visible_people.update(
            np.unique(visible["actor_id"][visible["semantic_tag"] == PEDESTRIAN]).tolist()
        )

        chase.write_image(out / "rgb" / f"{stem}.jpg", view, 94)
        chase.write_image(out / "front" / f"{stem}.jpg", image_data(sensors["front"]), 93)
        chase.write_image(out / "mask" / f"{stem}.png", body)
        depth_cm = np.minimum(np.rint(depth * 100), 65535).astype("<u2")
        chase.write_image(out / "depth" / f"{stem}.png", depth_cm)
        if index % 30 == 0:
            print(f"Frame {index}/{args.frames}: {len(lidar)} visible LiDAR returns", flush=True)

    chase.write_json(out / "cloud-counts.json", counts)
    chase.write_json(out / "road-frac.json", road_fractions)
    np.savez(out / "poses.npz", **poses)
    return {
        "visible_car_ids": sorted(visible_cars),
        "visible_pedestrian_ids": sorted(visible_people),
    }


def capture(args):
    import carla
    from data.carla import carla_chase as chase
    from data.carla.ego_render import configure_ego_renderer
    from data.carla.live_export import map_session

    client = carla.Client(args.host, args.port)
    client.set_timeout(120)
    version = client.get_server_version()
    if version not in chase.CARLA_1_0_VERSIONS or client.get_client_version() != version:
        raise RuntimeError(
            f"Matching CARLA 1.0 client and server required; got {client.get_client_version()} / {version}"
        )
    args.map_reference_dir = None
    args.max_sensor_lag = 12
    with (
        chase.output_directory(args.output) as out,
        map_session(client, args.map, args) as (world, tm, population),
    ):
        weather = carla.WeatherParameters.ClearNoon
        weather.sun_azimuth_angle = 230
        weather.sun_altitude_angle = 47
        world.set_weather(weather)
        configure_ego_renderer(args.host, args.port, weather.sun_altitude_angle)
        tm.set_random_device_seed(args.seed)
        ego, rig, inbox = None, [], Queue()
        try:
            # The published scene populated a 20-second road-graph horizon.
            # Cover the whole capture for longer clips as well.
            route_frames = max(20 * args.fps, args.frames)
            spawn, location, route = population.choose_route(
                args.spawn_point, args.seed, route_frames, args.fps
            )
            blueprint = world.get_blueprint_library().find("vehicle.mini.cooper")
            blueprint.set_attribute("role_name", "hero")
            if blueprint.has_attribute("color"):
                blueprint.set_attribute("color", "190,199,202")
            ego = world.spawn_actor(blueprint, location)
            ego.set_autopilot(True, args.tm_port)
            population.populate(
                ego, route, args.seed, "high", args.vehicles, args.walkers, allow_animals=False
            )
            keys = attach_rig(world, ego, rig, inbox, args.fps)
            visibility = record_frames(world, ego, inbox, keys, args, population, out)
            chase.write_json(
                out / "capture.json",
                dict(
                    carla_version=version,
                    map=args.map,
                    seed=args.seed,
                    spawn_point=spawn,
                    fps=args.fps,
                    frames=args.frames,
                    warmup=args.warmup,
                    ego_id=ego.id,
                    ego_blueprint=blueprint.id,
                    population=population.manifest,
                    **visibility,
                ),
            )
        finally:
            try:
                population.close()
            finally:
                chase.stop_rig(client, rig, ego)


if __name__ == "__main__":
    options = arguments()
    sys.path.insert(0, str(options.fsd_root.resolve()))
    capture(options)
