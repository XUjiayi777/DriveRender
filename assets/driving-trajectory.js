(() => {
  'use strict';

  // The original clean clips show planar trajectory previews and lateral offsets, without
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
  const straight = [0, 0];
  const cases = {
    'view-1': { seconds: 21, sampleSeconds: .75, length: 65, center: straight, offset: leftOutAndBack, lateralScale: -1 },
    'view-2': { seconds: 21, sampleSeconds: .75, length: 61, center: [0, .5, 1.8, 3.9, 6.4, 7.9, 8.5, 8.8], offset: leftTwice, lateralScale: -1 },
    'view-3': { seconds: 21, sampleSeconds: .75, length: 63, center: straight, offset: rightAtEnd, lateralScale: 1 },
    ...window.waymoDrivingPoses,
    ...window.nuscenesLongDrivingPoses,
    ...window.t2LongDrivingPoses,
  };
  const sourceColor = '#2885b0';
  const renderColor = '#b57d20';
  const overviewBounds = new WeakMap();
  const connectionLayers = new WeakMap();
  const trailPalettes = new WeakMap();

  const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
  const mix = (a, b, t) => a + (b - a) * t;
  const point = (x, y, z) => ({ x, y, z });
  const add = (a, b) => point(a.x + b.x, a.y + b.y, a.z + b.z);
  const subtract = (a, b) => point(a.x - b.x, a.y - b.y, a.z - b.z);
  const scale = (a, k) => point(a.x * k, a.y * k, a.z * k);
  const dot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
  const cross = (a, b) => point(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
  const normalize = (a) => scale(a, 1 / (Math.hypot(a.x, a.y, a.z) || 1));
  const normal = (direction) => point(direction.z, 0, -direction.x);

  function poseVector(route, track, progress, component = 0) {
    const samples = route.displayPoses?.[track] || route.poses[track];
    // The last camera pose holds for the final video frame's full duration.
    const seconds = clamp(progress * route.seconds, 0, route.seconds);
    const times = route.timestamps;
    let index, fraction;
    if (times) {
      // Native camera frames are irregularly spaced: locate by actual media time.
      let lo = 0, hi = times.length - 1;
      while (lo + 1 < hi) {
        const mid = Math.floor((lo + hi) / 2);
        if (times[mid] <= seconds) lo = mid; else hi = mid;
      }
      index = Math.min(lo, samples.length - 2);
      fraction = clamp((seconds - times[index]) / (times[index + 1] - times[index]), 0, 1);
    } else {
      const position = clamp(seconds * route.fps, 0, samples.length - 1);
      index = Math.min(Math.floor(position), samples.length - 2);
      fraction = position - index;
    }
    const a = samples[index], b = samples[index + 1];
    if (route.smoothInterpolation) {
      const before = samples[Math.max(0, index - 1)];
      const after = samples[Math.min(samples.length - 1, index + 2)];
      const u = fraction;
      return point(...[0, 1, 2].map(axis => {
        const j = component + axis;
        const interval = times ? times[index + 1] - times[index] : 1;
        const previousSpan = times ? times[index + 1] - times[Math.max(0, index - 1)] : 2;
        const nextSpan = times ? times[Math.min(times.length - 1, index + 2)] - times[index] : 2;
        const m0 = index === 0 ? b[j] - a[j] : (b[j] - before[j]) * interval / previousSpan;
        const m1 = index + 2 >= samples.length ? b[j] - a[j] : (after[j] - a[j]) * interval / nextSpan;
        return (2*u*u*u-3*u*u+1)*a[j] + (u*u*u-2*u*u+u)*m0
          + (-2*u*u*u+3*u*u)*b[j] + (u*u*u-u*u)*m1;
      }));
    }
    return point(...[0, 1, 2].map(axis => mix(a[component + axis], b[component + axis], fraction)));
  }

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

  function getTrailPalette(ctx, height) {
    const cached = trailPalettes.get(ctx);
    if (cached?.height === height) return cached;
    // Fade the colored routes over 32 pixels around the play/seek controls.
    function fade(color) {
      const gradient = ctx.createLinearGradient(0, height - 44, 0, height - 12);
      gradient.addColorStop(0, color);
      gradient.addColorStop(.45, color + '75');
      gradient.addColorStop(.70, color + '16');
      gradient.addColorStop(1, color + '00');
      return gradient;
    }
    const palette = { height, source: fade(sourceColor), ours: fade(renderColor) };
    trailPalettes.set(ctx, palette);
    return palette;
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

  function cameraGeometry(anchor, direction, size) {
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
    return { base, corners };
  }

  function fitProjection(project, vertices, width, height) {
    const pixels = vertices.map(project).filter(p => p && Number.isFinite(p.x) && Number.isFinite(p.y));
    if (!pixels.length) return project;
    const xs = pixels.map(p => p.x), ys = pixels.map(p => p.y);
    const left = Math.min(...xs), right = Math.max(...xs);
    const top = Math.min(...ys), bottom = Math.max(...ys);
    // Reserve the controls and leave room for the frustum strokes and dots.
    const margin = 10, floor = Math.max(margin + 1, height - 56);
    const zoom = Math.min(1, Math.max(1, width - margin * 2) / Math.max(1, right - left),
      (floor - margin) / Math.max(1, bottom - top));
    const shiftX = clamp(0, margin - left * zoom, width - margin - right * zoom);
    const shiftY = clamp(0, margin - top * zoom, floor - bottom * zoom);
    return vertex => {
      const p = project(vertex);
      return p ? { x: p.x * zoom + shiftX, y: p.y * zoom + shiftY } : null;
    };
  }

  function drawCamera(ctx, project, anchor, direction, color, size, opacity) {
    const { base, corners } = cameraGeometry(anchor, direction, size);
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
    return origin;
  }

  function positionConnections(layer) {
    if (!layer.origins) return;
    for (const link of layer.links) {
      const origin = layer.origins[link.track];
      if (!origin) {
        link.group.setAttribute('visibility', 'hidden');
        continue;
      }
      link.group.removeAttribute('visibility');
      const x = (layer.canvasX + origin.x).toFixed(2);
      const y = (layer.canvasY + origin.y).toFixed(2);
      const bend = link.stacked ? link.endX + ',' + y : x + ',' + link.endY;
      const points = x + ',' + y + ' ' + bend + ' ' + link.endX + ',' + link.endY;
      if (points === link.points) continue;
      link.points = points;
      link.line.setAttribute('points', points);
      link.startDot.setAttribute('cx', x);
      link.startDot.setAttribute('cy', y);
    }
  }

  function getConnectionLayer(canvas) {
    if (connectionLayers.has(canvas)) return connectionLayers.get(canvas);
    const stage = canvas.closest('.driving-stage');
    if (!stage) return null;
    const create = tag => document.createElementNS('http://www.w3.org/2000/svg', tag);
    const svg = create('svg');
    svg.classList.add('pose-connections');
    svg.setAttribute('aria-hidden', 'true');
    svg.setAttribute('pointer-events', 'none');
    const links = [...stage.querySelectorAll('video[data-track]')].map(video => {
      const track = video.dataset.track;
      const color = track === 'source' ? sourceColor : renderColor;
      const group = create('g');
      group.dataset.track = track;
      group.setAttribute('fill', color);
      const line = create('polyline');
      line.setAttribute('fill', 'none');
      line.setAttribute('stroke', color);
      line.setAttribute('stroke-width', '1.5');
      line.setAttribute('stroke-linejoin', 'round');
      line.setAttribute('stroke-dasharray', '5 3');
      const startDot = create('circle');
      startDot.classList.add('pose-origin');
      startDot.setAttribute('r', '4');
      const endDot = create('circle');
      endDot.classList.add('pose-end');
      endDot.setAttribute('r', '4.5');
      group.append(line, startDot, endDot);
      svg.append(group);
      return { video, track, group, line, startDot, endDot };
    });
    stage.append(svg);
    const layer = { links };
    // Endpoints only change with layout. Playback only updates projected origins.
    function measure() {
      const box = svg.getBoundingClientRect();
      const c = canvas.getBoundingClientRect();
      const controls = stage.querySelector('.pose-controls').getBoundingClientRect();
      layer.canvasX = c.left - box.left;
      layer.canvasY = c.top - box.top;
      for (const link of links) {
        const r = link.video.getBoundingClientRect();
        const style = getComputedStyle(link.video);
        const halfBorder = parseFloat(style.borderTopWidth) / 2 || 0;
        link.stacked = r.bottom <= c.top || r.top >= c.bottom;
        let x, y;
        if (link.stacked) {
          // Terminate on the rounded border so the vertical leg stays outside the controls.
          const radius = parseFloat(style.borderTopLeftRadius) || 0;
          const inset = Math.max(halfBorder, Math.min(radius, r.width * .012));
          x = link.track === 'source' ? r.left + inset : r.right - inset;
          const borderRadius = Math.max(0, radius - halfBorder);
          const arcInset = Math.max(halfBorder, radius - Math.sqrt(Math.max(0,
            borderRadius ** 2 - (radius - inset) ** 2)));
          y = r.bottom <= c.top ? r.bottom - arcInset : r.top + arcInset;
        } else {
          x = r.left < c.left ? r.right - halfBorder : r.left + halfBorder;
          y = link.track === 'source'
            ? Math.min(r.top + r.height * .82, controls.top - 18)
            : r.top + r.height * .09;
        }
        link.endX = (x - box.left).toFixed(2);
        link.endY = (y - box.top).toFixed(2);
        link.endDot.setAttribute('cx', link.endX);
        link.endDot.setAttribute('cy', link.endY);
      }
      positionConnections(layer);
    }
    connectionLayers.set(canvas, layer);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(stage);
    observer.observe(canvas);
    for (const link of links) observer.observe(link.video.parentElement);
    return layer;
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
    const sourcePath = (p) => route.poses ? poseVector(route, 'source', p) : centerline(route, p);
    const renderPath = (p) => route.poses ? poseVector(route, 'ours', p)
      : add(sourcePath(p), scale(normal(heading(sourcePath, p)), sampleOffset(route, p)));
    const sourceDirection = (p) => route.poses ? normalize(poseVector(route, 'source', p, 3)) : heading(sourcePath, p);
    const renderDirection = (p) => route.poses ? normalize(poseVector(route, 'ours', p, 3)) : heading(renderPath, p);
    const source = sourcePath(progress);
    const rendered = renderPath(progress);
    const look = route.poses ? renderDirection(progress) : heading(renderPath, progress, .055);
    const transition = canvas.hasAttribute('data-overview-intro') ? clamp((time - 1.2) / 3, 0, 1) : 1;
    const follow = transition * transition * (3 - 2 * transition);
    const bounds = follow < 1 ? getOverviewBounds(route, sourcePath, renderPath) : null;
    const size = clamp(245 / width, 1, 3.2);
    const groundProjection = makeProjection(rendered, look, width, height, bounds, follow, size);
    const lift = height * .09;
    const initialProjection = p => {
      const screen = groundProjection(p);
      if (screen) screen.y -= lift;
      return screen;
    };

    const start = mix(0, Math.max(0, progress - 24 / route.length), follow);
    const end = mix(1, Math.min(1, progress + 36 / route.length), follow);
    const sourceAhead = sampleTrail(sourcePath, progress, end);
    const oursAhead = sampleTrail(renderPath, progress, end);
    const sourceBehind = sampleTrail(sourcePath, start, progress);
    const oursBehind = sampleTrail(renderPath, start, progress);
    const sourceHeading = sourceDirection(progress), oursHeading = renderDirection(progress);
    const sourceCamera = cameraGeometry(source, sourceHeading, size * 1.18);
    const oursCamera = cameraGeometry(rendered, oursHeading, size);
    const project = fitProjection(initialProjection,
      [...sourceAhead, ...oursAhead, ...sourceBehind, ...oursBehind,
        source, sourceCamera.base, ...sourceCamera.corners,
        rendered, oursCamera.base, ...oursCamera.corners], width, height);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, width, Math.max(1, height - 50));
    ctx.clip();
    drawGrid(ctx, project, rendered, route.length, follow);
    const trails = getTrailPalette(ctx, height);
    if (end > progress) {
      drawTrail(ctx, project, sourceAhead, trails.source, false, 1.75);
      drawTrail(ctx, project, oursAhead, trails.ours, false, 1.3);
    }
    if (start < progress) {
      drawTrail(ctx, project, sourceBehind, trails.source, true, 2.55);
      drawTrail(ctx, project, oursBehind, trails.ours, true, 1.85);
    }
    const sourceOrigin = drawCamera(ctx, project, source, sourceHeading, sourceColor, size * 1.18, .98);
    const oursOrigin = drawCamera(ctx, project, rendered, oursHeading, renderColor, size, 1);
    ctx.restore();
    const layer = getConnectionLayer(canvas);
    if (layer) {
      layer.origins = { source: sourceOrigin, ours: oursOrigin };
      positionConnections(layer);
    }
  };
})();
