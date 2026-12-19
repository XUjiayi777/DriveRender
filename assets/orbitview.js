(() => {
  'use strict';
  const root = document.getElementById('rv-orbit');
  if (!root) return;
  const generated = root.querySelector('#rv-orbit-generated');
  const play = root.querySelector('#rv-orbit-play');
  const seek = root.querySelector('#rv-orbit-time');
  const clock = root.querySelector('#rv-orbit-clock');
  const status = root.querySelector('.rv-orbit-status');
  const retry = root.querySelector('#rv-orbit-retry');
  const sceneButtons = [...root.querySelectorAll('[data-orbit-scene]')];
  const groups = [...root.querySelectorAll('[data-rv-group]')];
  const stage = root.querySelector('.rv-orbit-stage');
  const caption = stage.querySelector('.rv-current');
  const scenes = {};
  for (const button of sceneButtons) {
    const { orbitScene, trajectory, preview, duration } = button.dataset;
    const poster = button.querySelector('img').getAttribute('src');
    scenes[orbitScene] = {
      trajectory, poster,
      preview: preview || poster.replace(/\.webp$/, '.mp4'),
      description: button.dataset.description,
      label: button.querySelector('strong').textContent,
      durationLabel: button.querySelector('small').textContent,
      duration: Number(duration),
    };
  }
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  let active = '';
  let visible = false;
  let hasEntered = false;
  let wantsPlay = !reducedMotion.matches;
  let pendingTime = 0;
  let scrubbing = false;
  let attempts = 0;
  let retryTimer;
  let bufferTimer;
  let frameRequest = null;

  function timeLabel(time) {
    return '0:' + time.toFixed(1).padStart(4, '0');
  }

  function updateClock() {
    if (scrubbing) return;
    if (generated.readyState >= 1 && !generated.error) pendingTime = generated.currentTime;
    seek.value = String(pendingTime);
    clock.value = timeLabel(pendingTime) + ' / ' + timeLabel(scenes[active].duration);
  }

  function startFrames() {
    if (frameRequest !== null || generated.paused) return;
    const frame = () => {
      frameRequest = null;
      updateClock();
      startFrames();
    };
    frameRequest = generated.requestVideoFrameCallback
      ? generated.requestVideoFrameCallback(frame)
      : requestAnimationFrame(frame);
  }

  function stopFrames() {
    if (frameRequest === null) return;
    if (generated.cancelVideoFrameCallback) generated.cancelVideoFrameCallback(frameRequest);
    else cancelAnimationFrame(frameRequest);
    frameRequest = null;
  }

  function reflectPlayback() {
    play.textContent = generated.paused ? 'Play' : 'Pause';
    play.setAttribute('aria-label', play.textContent + ' RealityView video');
  }

  // Give autoplay a short head start while other page media are downloading.
  // Manual play and browsers that limit preload must not wait indefinitely.
  function finishBuffering() {
    clearTimeout(bufferTimer);
    bufferTimer = null;
    reconcile();
  }

  function checkBuffer() {
    if (!bufferTimer || generated.seeking) return;
    const ranges = generated.buffered;
    const scene = scenes[active];
    const target = Math.min(pendingTime + 4, scene.duration);
    for (let i = 0; i < ranges.length; i++) {
      if (ranges.start(i) <= pendingTime && ranges.end(i) >= target) {
        finishBuffering();
        break;
      }
    }
  }

  function reconcile() {
    // Start on page load. Once the gallery has been seen, pause it offscreen.
    if ((hasEntered && !visible) || document.hidden || root.hidden || !wantsPlay || scrubbing) {
      generated.pause();
    } else if (!bufferTimer && generated.paused && generated.src && !generated.error) {
      generated.play().catch(error => {
        if (error.name === 'AbortError' || generated.error) return;
        // Some browsers only allow muted playback when the video is in view.
        if (error.name === 'NotAllowedError' && !visible) {
          reflectPlayback();
          return;
        }
        wantsPlay = false;
        reflectPlayback();
        status.textContent = 'Video playback is unavailable. Try the play button again.';
        status.hidden = false;
      });
    }
    reflectPlayback();
  }

  function loadPreview() {
    clearTimeout(retryTimer);
    clearTimeout(bufferTimer);
    const preloadLimit = generated.src ? 6000 : 10000;
    bufferTimer = wantsPlay ? setTimeout(finishBuffering, preloadLimit) : null;
    stopFrames();
    retry.hidden = true;
    const suffix = attempts ? '&retry=' + Date.now() : '';
    generated.src = scenes[active].preview + '?v=2' + suffix;
    reconcile();
  }

  function selectCase(scene) {
    const selected = scenes[scene];
    if (!selected || scene === active) return;
    const reload = !!active;
    active = scene;
    attempts = 0;
    pendingTime = 0;
    status.hidden = true;
    const trajectory = groups.find(button => button.dataset.rvGroup === selected.trajectory);
    groups.forEach(button => button.setAttribute('aria-pressed', String(button === trajectory)));
    sceneButtons.forEach(button => {
      button.hidden = button.dataset.trajectory !== selected.trajectory;
      button.setAttribute('aria-pressed', String(button.dataset.orbitScene === scene));
    });
    caption.querySelector('strong').textContent = selected.label;
    caption.querySelector('span').textContent = selected.durationLabel;
    caption.querySelector('#rv-scene-description').textContent = selected.description;
    const motion = trajectory.querySelector('strong').textContent;
    generated.setAttribute('aria-label', [motion, selected.label, selected.durationLabel].join(', '));
    generated.poster = selected.poster;
    seek.max = String(selected.duration - .1);
    seek.value = '0';
    clock.value = timeLabel(0) + ' / ' + timeLabel(selected.duration);
    if (reload) loadPreview();
  }

  generated.addEventListener('loadedmetadata', () => {
    if (pendingTime > 0) generated.currentTime = pendingTime;
  });
  generated.addEventListener('progress', checkBuffer);
  generated.addEventListener('seeked', updateClock);
  generated.addEventListener('playing', startFrames);
  generated.addEventListener('pause', () => { stopFrames(); reflectPlayback(); });
  generated.addEventListener('waiting', stopFrames);
  generated.addEventListener('canplay', () => { status.hidden = true; checkBuffer(); });
  generated.addEventListener('error', () => {
    if (!generated.error) return;
    stopFrames();
    status.hidden = false;
    if (attempts < 2) {
      status.textContent = 'Reconnecting video…';
      retryTimer = setTimeout(loadPreview, 400 * ++attempts);
    } else {
      status.textContent = 'The video connection was interrupted. Select Retry video to reconnect.';
      retry.hidden = false;
    }
  });
  retry.addEventListener('click', () => {
    attempts = 0;
    status.textContent = 'Reconnecting video…';
    loadPreview();
  });
  sceneButtons.forEach(button => button.addEventListener('click', () => selectCase(button.dataset.orbitScene)));
  play.addEventListener('click', () => {
    wantsPlay = generated.paused;
    if (!generated.src || generated.error) loadPreview();
    finishBuffering();
  });

  // Commit one seek on release instead of starting a new range request per pixel.
  seek.addEventListener('pointerdown', event => {
    seek.setPointerCapture(event.pointerId);
    scrubbing = true;
    reconcile();
  });
  seek.addEventListener('input', () => {
    pendingTime = seek.valueAsNumber;
    clock.value = timeLabel(pendingTime) + ' / ' + timeLabel(scenes[active].duration);
    if (!scrubbing) generated.currentTime = pendingTime;
  });
  seek.addEventListener('lostpointercapture', () => {
    if (!scrubbing) return;
    scrubbing = false;
    generated.currentTime = pendingTime;
    reconcile();
  });

  groups.forEach(button => button.addEventListener('click', () => {
    if (button.getAttribute('aria-pressed') === 'true') return;
    const first = sceneButtons.find(candidate => candidate.dataset.trajectory === button.dataset.rvGroup);
    selectCase(first.dataset.orbitScene);
  }));
  selectCase(sceneButtons[0].dataset.orbitScene);
  if (wantsPlay) loadPreview();
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    if (visible) hasEntered = true;
    if (visible && !generated.src) loadPreview();
    else reconcile();
  }).observe(stage);
  document.addEventListener('visibilitychange', reconcile);
  reducedMotion.addEventListener('change', () => {
    wantsPlay = !reducedMotion.matches;
    reconcile();
  });
})();
