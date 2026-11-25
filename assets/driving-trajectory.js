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
  const sourceColor = '#72c5ee';
  const renderColor = '#f1c574';

  const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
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

  function makeFollowProjection(ours, direction, width, height) {
    const side = normal(direction);
    const eye = add(ours, add(scale(direction, -23), add(scale(side, 27), point(0, 22, 0))));
    const aim = add(ours, add(scale(direction, 3.5), point(0, .35, 0)));
    const forward = normalize(subtract(aim, eye));
    const cameraRight = normalize(cross(point(0, 1, 0), forward));
    const cameraUp = cross(forward, cameraRight);
    const focal = Math.min(width * .92, height * 1.84);
    return (p) => {
      const relative = subtract(p, eye);
      const depth = dot(relative, forward);
      if (depth < 1) return null;
      return {
        x: width * .46 + focal * dot(relative, cameraRight) / depth,
        y: height * .53 - focal * dot(relative, cameraUp) / depth,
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

  function drawGrid(ctx, project, focus) {
    const step = 4;
    const middle = Math.round(focus.x / step) * step;
    const near = Math.floor((focus.z - 22) / step) * step;
    const far = Math.ceil((focus.z + 45) / step) * step;
    ctx.strokeStyle = '#6a9cac';
    ctx.lineWidth = .6;
    for (let i = -7; i <= 7; i++) {
      const x = middle + i * step;
      ctx.globalAlpha = .09 + .10 * (1 - Math.abs(i) / 7);
      polygon(ctx, [point(x, 0, near), point(x, 0, far)], project);
      ctx.stroke();
    }
    for (let z = near; z <= far; z += step) {
      ctx.globalAlpha = .08 + .10 * clamp(1 - Math.abs(z - focus.z) / 43, 0, 1);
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
    if (active) {
      ctx.shadowColor = color;
      ctx.shadowBlur = 4;
    } else {
      ctx.setLineDash([3, 3]);
    }
    polygon(ctx, trail, project);
    ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.setLineDash([]);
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
    ctx.shadowColor = color;
    ctx.shadowBlur = 4;
    ctx.stroke();
    for (const corner of corners) {
      polygon(ctx, [base, corner], project);
      ctx.stroke();
    }
    ctx.shadowBlur = 0;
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
    ctx.fillStyle = '#0b222d';
    ctx.fillRect(0, 0, width, height);
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';

    const duration = Number.isFinite(durationSeconds) && durationSeconds > 0 ? durationSeconds : route.seconds;
    const progress = clamp((Number.isFinite(timeSeconds) ? timeSeconds : 0) / duration, 0, 1);
    const sourcePath = (p) => centerline(route, p);
    const renderPath = (p) => add(sourcePath(p), scale(normal(heading(sourcePath, p)), sampleOffset(route, p)));
    const source = sourcePath(progress);
    const rendered = renderPath(progress);
    const look = heading(renderPath, progress, .055);
    const project = makeFollowProjection(rendered, look, width, height);
    drawGrid(ctx, project, rendered);

    const start = Math.max(0, progress - 24 / route.length);
    const end = Math.min(1, progress + 36 / route.length);
    if (end > progress) {
      drawTrail(ctx, project, sampleTrail(sourcePath, progress, end), sourceColor, false, 1.75);
      drawTrail(ctx, project, sampleTrail(renderPath, progress, end), renderColor, false, 1.3);
    }
    if (start < progress) {
      drawTrail(ctx, project, sampleTrail(sourcePath, start, progress), sourceColor, true, 2.55);
      drawTrail(ctx, project, sampleTrail(renderPath, start, progress), renderColor, true, 1.85);
    }
    drawCamera(ctx, project, source, heading(sourcePath, progress), sourceColor, 1.13, .88);
    drawCamera(ctx, project, rendered, heading(renderPath, progress), renderColor, 1, 1);
  };
})();
