(() => {
  'use strict';
  const root = document.getElementById('rv-orbit');
  if (!root) return;
  const section = document.getElementById('realityview');
  const simulation = section.querySelector('#rv-simulation');
  const modeButtons = [...section.querySelectorAll('[data-reality-mode]')];
  const generated = root.querySelector('#rv-orbit-generated');
  const gt = root.querySelector('#rv-orbit-gt');
  const play = root.querySelector('#rv-orbit-play');
  const seek = root.querySelector('#rv-orbit-time');
  const clock = root.querySelector('#rv-orbit-clock');
  const status = root.querySelector('.rv-orbit-status');
  const retry = root.querySelector('#rv-orbit-retry');
  const modelButtons = [...root.querySelectorAll('[data-orbit-model]')];
  const sceneButtons = [...root.querySelectorAll('[data-orbit-scene]')];
  const base = 'assets/realityview/orbit/';
  const mediaVersion = '?v=orbit-playback-v2';
  const models = { '14b4': '14B · 4-step DMD', '14b1': '14B · 1-step DMD', '13b4': '1.3B · 4-step DMD', '13b2': '1.3B · 2-step DMD' };
  const scenes = {
    '152': 'Tree-lined avenue',
    '001': 'Sunlit residential street',
    '183': 'Sunny boulevard',
  };
  let activeScene = '';
  let activeModel = '14b4';
  let active = '';
  let wantsPlay = false;
  let frameRequest = null;
  let scrubbing = false;
  let pendingTime = 0;
  let pendingResume = false;
  let revision = 0;
  let playAttempt = 0;
  let recoverPlayback = false;
  const mediaState = new Map();

  // The source video is a 2-column, 3-row atlas. Decode it once so all five
  // spatially arranged camera views always show the same source frame.
  const cameraTiles = [...root.querySelectorAll('[data-gt-camera]')].map(canvas => {
    const crops = { 1: [0, 0], 0: [416, 0], 2: [0, 240], 3: [416, 240], 4: [0, 480] };
    return { canvas, context: canvas.getContext('2d'), crop: crops[canvas.dataset.gtCamera] };
  });
  const gtPoster = new Image();
  let gtFrameRequest = null;

  // Trim the baked-in label strip; camera names are compact HTML badges.
  function drawCameras() {
    const source = gt.readyState >= 2 ? gt : gtPoster;
    if (source === gtPoster && (!gtPoster.complete || !gtPoster.naturalWidth)) return;
    cameraTiles.forEach(({ canvas, context, crop }) => {
      if (context) context.drawImage(source, crop[0], crop[1] + 44, 416, 196, 0, 0, canvas.width, canvas.height);
    });
  }

  function stopCameraFrames() {
    if (gtFrameRequest === null) return;
    if (gt.cancelVideoFrameCallback) gt.cancelVideoFrameCallback(gtFrameRequest);
    else cancelAnimationFrame(gtFrameRequest);
    gtFrameRequest = null;
  }

  function startCameraFrames() {
    if (gtFrameRequest !== null) return;
    const frame = () => {
      gtFrameRequest = null;
      drawCameras();
      if (!gt.paused) startCameraFrames();
    };
    gtFrameRequest = gt.requestVideoFrameCallback
      ? gt.requestVideoFrameCallback(frame)
      : requestAnimationFrame(frame);
  }

  gtPoster.addEventListener('load', drawCameras);
  gtPoster.src = gt.poster;
  ['loadeddata', 'seeked', 'timeupdate'].forEach(event => gt.addEventListener(event, drawCameras));
  gt.addEventListener('play', startCameraFrames);
  gt.addEventListener('pause', () => { stopCameraFrames(); drawCameras(); });

  function mediaStatus() {
    const states = [...mediaState.values()];
    const failed = states.some(state => state.failed && state.attempts >= 2);
    const reconnecting = states.some(state => state.reconnecting);
    retry.hidden = !failed;
    status.hidden = !failed && !reconnecting;
    if (failed) status.textContent = 'The video connection was interrupted. Select Retry video to reconnect.';
    else if (reconnecting) status.textContent = 'Reconnecting video…';
  }

  function loadMedia(video, url) {
    const previous = mediaState.get(video);
    if (previous) clearTimeout(previous.timer);
    mediaState.set(video, { url, attempts: 0, failed: false, reconnecting: false, timer: null });
    video.src = url;
    video.load();
  }

  function retryMedia(video) {
    const state = mediaState.get(video);
    if (!state) return;
    state.attempts++;
    state.failed = false;
    state.reconnecting = true;
    // Retry the canonical URL first, then bypass any cached failed response.
    video.src = state.attempts === 1 ? state.url.split('?')[0]
      : `${state.url}&reload=${Date.now()}`;
    video.load();
    mediaStatus();
  }

  function retryFailed() {
    for (const [video, state] of mediaState) {
      if (!state.failed) continue;
      clearTimeout(state.timer);
      state.attempts = 0;
      retryMedia(video);
    }
  }

  function mediaRecovered(video) {
    const state = mediaState.get(video);
    if (!state || video.readyState < 2 || video.error) return;
    state.failed = false;
    state.reconnecting = false;
    mediaStatus();
    if (recoverPlayback && [...mediaState.keys()].every(v => v.readyState >= 2 && !v.seeking && !v.error)) {
      recoverPlayback = false;
      playTogether();
    }
  }

  function timeLabel(time) {
    const safe = Math.max(0, time || 0);
    const minutes = Math.floor(safe / 60);
    const seconds = (safe % 60).toFixed(1).padStart(4, '0');
    return `${minutes}:${seconds}`;
  }

  function updateClock() {
    const duration = Number.isFinite(generated.duration) ? generated.duration : 19;
    if (generated.readyState >= 2) pendingTime = generated.currentTime;
    if (!scrubbing) seek.value = String(Math.min(generated.currentTime, Number(seek.max)));
    clock.value = `${timeLabel(generated.currentTime)} / ${timeLabel(duration)}`;
  }

  function alignGT(force = false) {
    if (gt.readyState < 1 || generated.readyState < 1 || gt.seeking) return;
    const difference = Math.abs(gt.currentTime - generated.currentTime);
    if (force || difference > 0.12) gt.currentTime = generated.currentTime;
  }

  function stopFrames() {
    if (frameRequest === null) return;
    if (generated.cancelVideoFrameCallback) generated.cancelVideoFrameCallback(frameRequest);
    else cancelAnimationFrame(frameRequest);
    frameRequest = null;
  }

  function nextFrame() {
    frameRequest = null;
    alignGT();
    updateClock();
    if (!generated.paused) startFrames();
  }

  function startFrames() {
    if (frameRequest !== null) return;
    frameRequest = generated.requestVideoFrameCallback
      ? generated.requestVideoFrameCallback(nextFrame)
      : requestAnimationFrame(nextFrame);
  }

  function pauseTogether() {
    recoverPlayback = false;
    playAttempt++;
    wantsPlay = false;
    pendingResume = false;
    generated.pause();
    gt.pause();
    stopFrames();
    play.textContent = 'Play';
    play.setAttribute('aria-label', 'Play generated video and observed views');
  }

  function videoReady(video) {
    if (video.readyState >= 2 && !video.seeking) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const events = ['loadeddata', 'canplay', 'seeked'];
      const clean = () => {
        events.forEach(event => video.removeEventListener(event, check));
        video.removeEventListener('error', fail);
      };
      const check = () => {
        if (video.readyState >= 2 && !video.seeking) { clean(); resolve(); }
      };
      const fail = () => { clean(); reject(new Error('Video unavailable')); };
      events.forEach(event => video.addEventListener(event, check));
      video.addEventListener('error', fail);
    });
  }

  async function playTogether() {
    const playRevision = revision;
    const attempt = ++playAttempt;
    const current = () => playRevision === revision && attempt === playAttempt && wantsPlay;
    wantsPlay = true;
    status.hidden = true;
    try {
      await Promise.all([videoReady(generated), videoReady(gt)]);
      if (!current()) return;
      alignGT(true);
      await videoReady(gt);
      if (!current()) return;
      await Promise.all([generated.play(), gt.play()]);
      if (!current()) return;
      alignGT();
      play.textContent = 'Pause';
      play.setAttribute('aria-label', 'Pause generated video and observed views');
      startFrames();
    } catch (error) {
      if (!current() || error.name === 'AbortError') return;
      pauseTogether();
      status.textContent = 'Video playback is unavailable. Try the play button again.';
      status.hidden = false;
    }
  }

  function selectCase(scene, model) {
    const sceneMediaVersion = scene === '183' ? '?v=day-gmos-20261126-v1' : mediaVersion;
    const slug = `waymo${scene}-${model}`;
    if (active === slug || !scenes[scene] || !models[model]) return;
    const time = active ? (generated.readyState >= 1 ? generated.currentTime : pendingTime) : 0;
    const resume = wantsPlay || pendingResume || recoverPlayback;
    const sceneChanged = activeScene !== scene;
    pauseTogether();
    revision++;
    active = slug;
    activeScene = scene;
    activeModel = model;
    modelButtons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.orbitModel === model)));
    sceneButtons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.orbitScene === scene)));
    generated.setAttribute('aria-label', `${scenes[scene]} generated by ${models[model]}`);
    generated.poster = `${base}${slug}.webp${sceneMediaVersion}`;
    pendingTime = time;
    pendingResume = resume;
    if (sceneChanged) {
      gt.poster = `${base}waymo${scene}-gt-all.webp${sceneMediaVersion}`;
      gtPoster.src = gt.poster;
      gt.setAttribute('aria-label', `Synchronized observed views of ${scenes[scene].toLowerCase()}`);
      loadMedia(gt, `${base}waymo${scene}-gt-all.mp4${sceneMediaVersion}`);
    }
    loadMedia(generated, `${base}${slug}.mp4${sceneMediaVersion}`);
    seek.value = String(time);
    seek.max = '18.9';
    clock.value = `${timeLabel(time)} / 0:19.0`;
    mediaStatus();
  }

  modelButtons.forEach(button => button.addEventListener('click', () => selectCase(activeScene, button.dataset.orbitModel)));
  sceneButtons.forEach(button => button.addEventListener('click', () => selectCase(button.dataset.orbitScene, activeModel)));
  modeButtons.forEach(button => button.addEventListener('click', () => {
    const waymo = button.dataset.realityMode === 'waymo';
    modeButtons.forEach(candidate => candidate.setAttribute('aria-pressed', String(candidate === button)));
    root.hidden = !waymo;
    simulation.hidden = waymo;
    if (!waymo) pauseTogether();
  }));
  retry.addEventListener('click', retryFailed);
  play.addEventListener('click', () => {
    if ([...mediaState.values()].some(state => state.failed)) {
      recoverPlayback = true;
      retryFailed();
    } else if (wantsPlay) pauseTogether();
    else playTogether();
  });
  seek.addEventListener('pointerdown', () => { scrubbing = true; });
  window.addEventListener('pointerup', () => { scrubbing = false; updateClock(); });
  window.addEventListener('pointercancel', () => { scrubbing = false; });
  seek.addEventListener('input', () => {
    const time = Number(seek.value);
    pendingTime = time;
    generated.currentTime = time;
    gt.currentTime = time;
    clock.value = `${timeLabel(time)} / ${timeLabel(generated.duration || 19)}`;
  });
  generated.addEventListener('loadedmetadata', () => {
    seek.max = String(Math.max(0, generated.duration - .1));
    generated.currentTime = Math.min(pendingTime, Number(seek.max));
    if (pendingResume) {
      pendingResume = false;
      playTogether();
    }
    updateClock();
  });
  gt.addEventListener('loadedmetadata', () => { gt.currentTime = pendingTime; });
  generated.addEventListener('timeupdate', () => { alignGT(); updateClock(); });
  generated.addEventListener('seeked', () => { alignGT(true); updateClock(); });
  generated.addEventListener('pause', stopFrames);
  for (const video of [generated, gt]) {
    for (const event of ['loadeddata', 'canplay', 'seeked']) {
      video.addEventListener(event, () => mediaRecovered(video));
    }
    video.addEventListener('error', () => {
      const state = mediaState.get(video);
      // A replaced source can leave an obsolete error event in the event queue.
      if (!state || !video.error) return;
      const resume = recoverPlayback || wantsPlay || pendingResume;
      const time = generated.readyState >= 1 ? generated.currentTime : pendingTime;
      pauseTogether();
      recoverPlayback = resume;
      pendingTime = time;
      state.failed = true;
      state.reconnecting = state.attempts < 2;
      clearTimeout(state.timer);
      if (state.reconnecting) {
        state.timer = setTimeout(() => {
          if (mediaState.get(video) === state) retryMedia(video);
        }, 400 * (state.attempts + 1));
      }
      mediaStatus();
    });
  }
  document.addEventListener('visibilitychange', () => { if (document.hidden) pauseTogether(); });
  new IntersectionObserver(([entry]) => { if (!entry.isIntersecting) pauseTogether(); }, { threshold: 0 }).observe(root);
  selectCase('152', '14b4');
})();
