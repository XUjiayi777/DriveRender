(() => {
  'use strict';

  // The clean clips show planar trajectory previews and lateral offsets, without
  // camera matrices. The centerlines below follow the visible blue curves in
  // the previews. Forward distance and elevation use display units.
  const leftOutAndBack = [
    0, 0, 0, .1, .9, 2.6, 4.6, 5.9, 6.4, 6.4, 6.4, 6.4, 6.4, 6.4, 6.4,
    6.4, 6.4, 6.4, 6.4, 6.4, 6.2, 5.4, 3.9, 2.3, .9, .2, 0, 0, 0,
  ];
  const leftTwice = [
    0, 0, 0, .1, .7, 1.6, 2.5, 3.1, 3.2, 3.2, 3.2, 3, 2.3, 1.4, .5, .1,
    0, 0, 0, .3, 1, 1.9, 2.7, 3.1, 3.2, 3.2, 3.2, 3.2, 3.2,
  ];
  const rightAtEnd = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, .3, 1, 2, 2.7,
    3.1, 3.2, 3.2, 3.2, 3.2, 3.2, 3.2,
  ];
  // Values read from the long-horizon clean preview at one-second intervals.
  // The final video overlays half these values on the same trajectory graphic.
  const longOffset = [
    0, 0, 0, 0, .1, .6, 1.6, 2.8, 3.7, 4, 4, 4, 4, 4, 4, 4, 3.9, 3.4,
    2.4, 1.2, .3, 0, 0, 0, 0, 0, 0, 0, 0,
  ];
  const straight = [0, 0];
  const cases = {
    'view-1': { seconds: 21, sampleSeconds: .75, length: 65, center: straight, offset: leftOutAndBack, lateralScale: -1 },
    'view-2': { seconds: 21, sampleSeconds: .75, length: 61, center: [0, .5, 1.8, 3.9, 6.4, 7.9, 8.5, 8.8], offset: leftTwice, lateralScale: -1 },
    'view-3': { seconds: 21, sampleSeconds: .75, length: 63, center: straight, offset: rightAtEnd, lateralScale: 1 },
    'long-1': { seconds: 27.5, sampleSeconds: 1, length: 77, center: [0, .2, -1.2, -2.4, -1.6, .7, 2.2, 2.8, 1.2], offset: longOffset, lateralScale: -.8 },
    'long-2': { seconds: 27.5, sampleSeconds: 1, length: 82, center: straight, offset: longOffset, lateralScale: -.8 },
  };
  const sourceColor = '#2885b0';
  const renderColor = '#b57d20';
  const overviewBounds = new WeakMap();

  const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
  const mix = (a, b, t) => a + (b - a) * t;
  const point = (x, y, z) => ({ x, y, z });
  const add = (a, b) => point(a.x + b.x, a.y + b.y, a.z + b.z);
  const subtract = (a, b) => point(a.x - b.x, a.y - b.y, a.z - b.z);
  const scale = (a, k) => point(a.x * k, a.y * k, a.z * k);
  const dot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
  const cross = (a, b) => point(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
  const normalize = (a) => scale(a, 1 / Math.hypot(a.x, a.y, a.z));
  const normal = (direction) => point(direction.z, 0, -direction.x);

  function sampleOffset(route, progress) {
    const samples = route.offset;
    const position = progress * route.seconds / route.sampleSeconds;
    const index = Math.min(Math.floor(position), samples.length - 2);
    const fraction = clamp(position - index, 0, 1);
    return (samples[index] + (samples[index + 1] - samples[index]) * fraction) * route.lateralScale;
  }

  function centerline(route, progress) {
    const values = route.center;
    const position = progress * (values.length - 1);
    const index = Math.min(Math.floor(position), values.length - 2);
    const u = position - index;
    const a = values[Math.max(0, index - 1)];
    const b = values[index];
    const c = values[index + 1];
    const d = values[Math.min(values.length - 1, index + 2)];
    const x = b + .5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)));
    return point(x, 0, route.length * progress);
  }

  function heading(path, progress, interval = .014) {
    return normalize(subtract(path(Math.min(1, progress + interval)), path(Math.max(0, progress - interval))));
  }

  function getOverviewBounds(route, sourcePath, renderPath) {
    if (overviewBounds.has(route)) return overviewBounds.get(route);
    const bothPaths = [...sampleTrail(sourcePath, 0, 1), ...sampleTrail(renderPath, 0, 1)];
    const xs = bothPaths.map(p => p.x);
    const zs = bothPaths.map(p => p.z);
    const bounds = { left: Math.min(...xs), right: Math.max(...xs), near: Math.min(...zs), far: Math.max(...zs) };
    overviewBounds.set(route, bounds);
    return bounds;
  }

  function makeProjection(ours, direction, width, height, bounds, follow, wireSize) {
    // Use the same chase-camera pose as before, with 1.5 times its focal length.
    const focal = 1.5 * Math.min(width * .92, height * 1.84);
    const offset = add(scale(direction, -26.5), add(scale(normal(direction), 27), point(0, 21.65, 0)));
    let aim = add(ours, add(scale(direction, 3.5), point(0, .35, 0)));
    let yaw = Math.atan2(offset.x, offset.z);
    let elevation = Math.atan2(offset.y, Math.hypot(offset.x, offset.z));
    let distance = Math.hypot(offset.x, offset.y, offset.z);
    if (bounds) {
      // In the top view the driving direction runs left to right. Fit both complete
      // routes, including space for the moving wireframes at their endpoints.
      const padding = 3 * wireSize;
      const pixelsPerUnit = Math.min(
        width * .90 / (bounds.far - bounds.near + 2 * padding),
        height * .84 / (bounds.right - bounds.left + 2 * padding),
      );
      const overviewDistance = focal / pixelsPerUnit + 1.25 + wireSize;
      const middle = point((bounds.left + bounds.right) / 2, 0, (bounds.near + bounds.far) / 2);
      aim = add(middle, scale(subtract(aim, middle), follow));
      const topYaw = Math.PI / 2;
      yaw = topYaw + follow * Math.atan2(Math.sin(yaw - topYaw), Math.cos(yaw - topYaw));
      elevation = mix(Math.PI / 2, elevation, follow);
      distance = Math.exp(mix(Math.log(overviewDistance), Math.log(distance), follow));
    }
    const bearing = point(Math.sin(yaw), 0, Math.cos(yaw));
    const forward = add(scale(bearing, -Math.cos(elevation)), point(0, -Math.sin(elevation), 0));
    const eye = subtract(aim, scale(forward, distance));
    // Define right from the bearing so that even the exact overhead view has a stable frame.
    const cameraRight = point(-bearing.z, 0, bearing.x);
    const cameraUp = cross(forward, cameraRight);
    return (p) => {
      const relative = subtract(p, eye);
      const depth = dot(relative, forward);
      if (depth < 1) return null;
      return {
        x: width * mix(.5, .46, follow) + focal * dot(relative, cameraRight) / depth,
        y: height * mix(.5, .53, follow) - focal * dot(relative, cameraUp) / depth,
      };
    };
  }

  function polygon(ctx, vertices, project, close = false) {
    ctx.beginPath();
    let connected = false;
    for (const vertex of vertices) {
      const p = project(vertex);
      if (!p) {
        connected = false;
        continue;
      }
      if (connected) ctx.lineTo(p.x, p.y);
      else ctx.moveTo(p.x, p.y);
      connected = true;
    }
    if (close) ctx.closePath();
  }

  function drawGrid(ctx, project, focus, length, follow) {
    const step = 4;
    const middle = Math.round(focus.x / step) * step;
    const near = Math.floor(mix(-12, focus.z - 22, follow) / step) * step;
    const far = Math.ceil(mix(length + 12, focus.z + 45, follow) / step) * step;
    ctx.strokeStyle = '#92999e';
    ctx.lineWidth = .8;
    for (let i = -7; i <= 7; i++) {
      const x = middle + i * step;
      ctx.globalAlpha = .22 + .18 * (1 - Math.abs(i) / 7);
      polygon(ctx, [point(x, 0, near), point(x, 0, far)], project);
      ctx.stroke();
    }
    for (let z = near; z <= far; z += step) {
      ctx.globalAlpha = .22 + .18 * clamp(1 - Math.abs(z - focus.z) / 43, 0, 1);
      polygon(ctx, [point(middle - 28, 0, z), point(middle + 28, 0, z)], project);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  function sampleTrail(path, start, end) {
    const trail = [];
    const steps = Math.max(2, Math.ceil((end - start) * 80));
    for (let index = 0; index <= steps; index++) {
      trail.push(path(start + (end - start) * index / steps));
    }
    return trail;
  }

  function drawTrail(ctx, project, trail, color, active, width) {
    if (trail.length < 2) return;
    const halfWidth = active ? .37 : .29;
    const leftEdge = [];
    const rightEdge = [];
    for (let index = 0; index < trail.length; index++) {
      const current = trail[index];
      const direction = normalize(subtract(trail[Math.min(trail.length - 1, index + 1)], trail[Math.max(0, index - 1)]));
      const edge = scale(normal(direction), halfWidth);
      leftEdge.push(subtract(current, edge));
      rightEdge.push(add(current, edge));
    }
    ctx.globalAlpha = active ? .22 : .12;
    ctx.fillStyle = color;
    polygon(ctx, [...leftEdge, ...rightEdge.reverse()], project, true);
    ctx.fill();

    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.globalAlpha = active ? .98 : .54;
    polygon(ctx, trail, project);
    ctx.stroke();
    ctx.globalAlpha = 1;
  }

  function drawCamera(ctx, project, anchor, direction, color, size, opacity) {
    const base = add(anchor, point(0, 1.25, 0));
    const front = add(base, add(scale(direction, 2.25 * size), point(0, -.2, 0)));
    const side = scale(normal(direction), 1.05 * size);
    const up = point(0, .68 * size, 0);
    const corners = [
      add(add(front, side), up),
      subtract(add(front, side), up),
      subtract(subtract(front, side), up),
      add(subtract(front, side), up),
    ];
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 1.25;
    ctx.globalAlpha = opacity * .20;
    polygon(ctx, corners, project, true);
    ctx.fill();
    ctx.globalAlpha = opacity;
    ctx.stroke();
    for (const corner of corners) {
      polygon(ctx, [base, corner], project);
      ctx.stroke();
    }
    ctx.globalAlpha = opacity * .45;
    polygon(ctx, [anchor, base], project);
    ctx.stroke();
    const origin = project(base);
    if (origin) {
      ctx.globalAlpha = opacity;
      ctx.beginPath();
      ctx.arc(origin.x, origin.y, 1.65, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  window.drawDrivingTrajectory = (canvas, id, timeSeconds, durationSeconds) => {
    const route = cases[id];
    if (!canvas || !route) return;
    const { width, height } = canvas.getBoundingClientRect();
    if (width < 1 || height < 1) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const bitmapWidth = Math.round(width * dpr);
    const bitmapHeight = Math.round(height * dpr);
    if (canvas.width !== bitmapWidth || canvas.height !== bitmapHeight) {
      canvas.width = bitmapWidth;
      canvas.height = bitmapHeight;
    }
    ctx.setTransform(bitmapWidth / width, 0, 0, bitmapHeight / height, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';

    const duration = Number.isFinite(durationSeconds) && durationSeconds > 0 ? durationSeconds : route.seconds;
    const time = clamp(Number.isFinite(timeSeconds) ? timeSeconds : 0, 0, duration);
    const progress = time / duration;
    const sourcePath = (p) => centerline(route, p);
    const renderPath = (p) => add(sourcePath(p), scale(normal(heading(sourcePath, p)), sampleOffset(route, p)));
    const source = sourcePath(progress);
    const rendered = renderPath(progress);
    const look = heading(renderPath, progress, .055);
    const transition = canvas.hasAttribute('data-overview-intro') ? clamp((time - 1.2) / 3, 0, 1) : 1;
    const follow = transition * transition * (3 - 2 * transition);
    const bounds = follow < 1 ? getOverviewBounds(route, sourcePath, renderPath) : null;
    const size = clamp(245 / width, 1, 3.2);
    const project = makeProjection(rendered, look, width, height, bounds, follow, size);
    drawGrid(ctx, project, rendered, route.length, follow);

    const start = mix(0, Math.max(0, progress - 24 / route.length), follow);
    const end = mix(1, Math.min(1, progress + 36 / route.length), follow);
    if (end > progress) {
      drawTrail(ctx, project, sampleTrail(sourcePath, progress, end), sourceColor, false, 1.75);
      drawTrail(ctx, project, sampleTrail(renderPath, progress, end), renderColor, false, 1.3);
    }
    if (start < progress) {
      drawTrail(ctx, project, sampleTrail(sourcePath, start, progress), sourceColor, true, 2.55);
      drawTrail(ctx, project, sampleTrail(renderPath, start, progress), renderColor, true, 1.85);
    }
    drawCamera(ctx, project, source, heading(sourcePath, progress), sourceColor, size * 1.18, .98);
    drawCamera(ctx, project, rendered, heading(renderPath, progress), renderColor, size, 1);
  };
})();
