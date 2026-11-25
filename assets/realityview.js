/* Each camera clip stores RGB above warp so both layers use the same decoded frame. */
(() => {
  'use strict';
  const section = document.getElementById('realityview');
  const find = selector => section.querySelector(selector);
  const cityList = find('.rv-cities');
  const stage = find('.rv-stage');
  const cloud = find('#rv-cloud-video');
  const camera = find('#rv-source');
  const videos = [cloud, camera];
  const cloudVersion = '?v=ec22b7257626';
  const poster = find('.rv-poster');
  const screen = find('.rv-screen');
  const canvas = find('#rv-canvas');
  const ctx = canvas.getContext('2d', { alpha: false });
  const slider = find('#rv-split');
  const play = find('#rv-play');
  const status = find('.rv-status');
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const cities = [
    ['eixample', 'Eixample'],
    ['town02', 'Town02'],
    ['town10hd', 'Town10HD']
  ];
  let visible = false;
  let loaded = false;
  let wantsPlay = !reducedMotion.matches;
  let activeCity;
  let revision = 0;
  let starting = false;
  let callback = null;
  let failed = false;

  function draw() {
    if (camera.readyState < 2 || !camera.videoWidth) return;
    const w = camera.videoWidth, h = camera.videoHeight / 2;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const split = Math.round(w * slider.valueAsNumber / 100);
    if (split > 0) ctx.drawImage(camera, 0, 0, split, h, 0, 0, split, h);
    if (split < w) ctx.drawImage(camera, split, h, w - split, h, split, 0, w - split, h);
    poster.hidden = true;
  }

  function nextFrame() {
    callback = null;
    draw();
    if (camera.paused) return;
    // One orbit spans several repetitions of the chase-camera clip.
    if (!camera.seeking && cloud.readyState >= 2 && camera.duration > 0) {
      const routeTime = cloud.currentTime % camera.duration;
      const drift = Math.abs(camera.currentTime - routeTime);
      if (Math.min(drift, camera.duration - drift) > .12) camera.currentTime = routeTime;
    }
    queueFrame();
  }

  function queueFrame() {
    if (callback !== null) return;
    callback = camera.requestVideoFrameCallback
      ? camera.requestVideoFrameCallback(nextFrame)
      : requestAnimationFrame(nextFrame);
  }

  function cancelFrame() {
    if (callback === null) return;
    if (camera.cancelVideoFrameCallback) camera.cancelVideoFrameCallback(callback);
    else cancelAnimationFrame(callback);
    callback = null;
  }

  function updateButton() {
    const playing = !camera.paused;
    play.classList.toggle('is-playing', playing);
    play.setAttribute('aria-label', playing ? 'Pause' : 'Play');
    play.title = playing ? 'Pause' : 'Play';
  }

  function pausePair() {
    videos.forEach(video => video.pause());
    cancelFrame();
    updateButton();
  }

  function reconcile() {
    if (!visible || document.hidden || !wantsPlay || failed) {
      pausePair();
      return;
    }
    if (starting || videos.some(video => video.readyState < 3) || videos.every(video => !video.paused)) return;
    const currentRevision = revision;
    starting = true;
    Promise.all(videos.map(video => video.play())).catch(error => {
      if (revision !== currentRevision || error.name === 'AbortError') return;
      wantsPlay = false;
      pausePair();
    }).finally(() => {
      if (currentRevision === revision) starting = false;
    });
  }

  function loadClips() {
    if (loaded) return;
    loaded = true;
    const path = 'assets/realityview/' + activeCity;
    cloud.src = path + '-cloud.mp4' + cloudVersion;
    camera.src = path + '-compare.mp4';
  }

  function selectCity(slug, label) {
    if (activeCity === slug) return;
    activeCity = slug;
    revision++;
    starting = false;
    pausePair();
    failed = false;
    play.disabled = false;
    status.hidden = true;
    loaded = false;
    const path = 'assets/realityview/' + slug;
    cloud.poster = path + '-cloud.webp' + cloudVersion;
    poster.hidden = false;
    poster.src = path + '-poster.webp';
    canvas.setAttribute('aria-label', label + ' chase camera RGB and warped point cloud');
    cloud.setAttribute('aria-label', label + ' orbit around the ego vehicle, point cloud and chase-camera frustum');
    cityList.querySelectorAll('button').forEach(button => {
      button.setAttribute('aria-pressed', String(button.dataset.city === slug));
    });
    if (visible) loadClips();
  }

  function updateDivider() {
    const rgb = slider.valueAsNumber;
    screen.style.setProperty('--split', rgb + '%');
    slider.setAttribute('aria-valuetext', rgb + '% RGB, ' + (100 - rgb) + '% warp');
    draw();
  }

  for (const [slug, label] of cities) {
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.city = slug;
    button.className = 'thumb';
    const frame = document.createElement('span');
    frame.className = 'thumb-img';
    const thumbnail = document.createElement('img');
    thumbnail.src = 'assets/realityview/' + slug + '-poster.webp';
    thumbnail.alt = '';
    frame.append(thumbnail);
    const name = document.createElement('span');
    name.className = 'thumb-title';
    name.textContent = label;
    button.append(frame, name);
    button.addEventListener('click', () => selectCity(slug, label));
    cityList.append(button);
  }
  for (let index = cities.length; index < 6; index++) {
    const placeholder = document.createElement('span');
    placeholder.className = 'thumb-img rv-unavailable';
    placeholder.textContent = 'unavailable';
    cityList.append(placeholder);
  }
  selectCity(...cities[0]);
  slider.addEventListener('input', updateDivider);
  updateDivider();
  play.addEventListener('click', () => {
    wantsPlay = camera.paused;
    reconcile();
  });
  for (const video of videos) {
    video.addEventListener('canplay', reconcile);
    video.addEventListener('waiting', () => {
      if (video.readyState < 3) pausePair();
    });
    video.addEventListener('error', () => {
      failed = true;
      pausePair();
      status.textContent = 'This city clip could not be loaded.';
      status.hidden = false;
      play.disabled = true;
    });
  }
  camera.addEventListener('loadeddata', draw);
  camera.addEventListener('seeked', draw);
  camera.addEventListener('playing', () => { updateButton(); queueFrame(); });
  camera.addEventListener('pause', updateButton);
  reducedMotion.addEventListener('change', () => { wantsPlay = !reducedMotion.matches; reconcile(); });
  document.addEventListener('visibilitychange', reconcile);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    if (visible) loadClips();
    reconcile();
  }).observe(stage);
})();
