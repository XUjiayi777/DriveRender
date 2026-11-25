/* Each comparison uses the rendered clip as its playback clock. */
(() => {
  'use strict';
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const mediaRoot = 'assets/driving-demos/';
  const formatTime = t => Math.floor(t / 60) + ':' + String(Math.floor(t % 60)).padStart(2, '0');

  function setup(section) {
    const stage = section.querySelector('.driving-stage');
    const canvas = stage.querySelector('canvas');
    const source = stage.querySelector('video[data-track="source"]');
    const ours = stage.querySelector('video[data-track="ours"]');
    const clips = [ours, source];
    const play = section.querySelector('.demo-play');
    const seek = section.querySelector('.demo-seek');
    const clock = section.querySelector('.demo-time');
    const errorText = section.querySelector('.demo-error');
    const choices = [...section.querySelectorAll('[data-example]')];
    const clipLength = section.id === 'viewpoints' ? 21 : 27.5;
    let example, visible = false, loaded = false, failed = false;
    let wantsPlay = !reducedMotion.matches, generation = 0, starting = false, frame = 0;

    function paint() {
      const t = ours.currentTime;
      const duration = Number.isFinite(ours.duration) ? ours.duration : clipLength;
      seek.value = Math.round(t / duration * 1000);
      clock.textContent = formatTime(t) + ' / ' + formatTime(duration);
      seek.setAttribute('aria-valuetext', clock.textContent);
      window.drawDrivingTrajectory(canvas, example, t, duration);
    }

    function updateButton() {
      const playing = !ours.paused;
      play.classList.toggle('is-playing', playing);
      play.title = playing ? 'Pause' : 'Play';
      play.setAttribute('aria-label', play.title);
    }

    function tick() {
      if (ours.paused) return;
      if (!source.seeking && !ours.seeking && Math.abs(source.currentTime - ours.currentTime) > .08) {
        source.currentTime = ours.currentTime;
      }
      paint();
      frame = requestAnimationFrame(tick);
    }

    function pause() {
      ++generation;
      starting = false;
      clips.forEach(v => v.pause());
      cancelAnimationFrame(frame);
      updateButton();
    }

    function reconcile() {
      if (!visible || document.hidden || !wantsPlay || failed) return pause();
      if (starting || clips.every(v => !v.paused) || clips.some(v => v.readyState < 3)) return;
      const revision = ++generation;
      starting = true;
      source.currentTime = ours.currentTime;
      Promise.all(clips.map(v => v.play())).catch(err => {
        if (revision === generation && err.name !== 'AbortError') {
          wantsPlay = false;
          pause();
        }
      }).finally(() => {
        if (revision === generation) starting = false;
      });
    }

    function load() {
      if (loaded) return;
      loaded = true;
      clips.forEach(v => {
        v.preload = 'auto';
        v.src = mediaRoot + example + '-' + v.dataset.track + '.mp4';
        v.load();
      });
    }

    function select(button) {
      if (example === button.dataset.example) return;
      const shouldLoad = visible || loaded;
      pause();
      example = button.dataset.example;
      choices.forEach(choice => choice.setAttribute('aria-pressed', String(choice === button)));
      failed = loaded = false;
      errorText.hidden = true;
      seek.disabled = true;
      if (shouldLoad) load();
      paint();
    }

    choices.forEach(button => button.addEventListener('click', () => select(button)));
    select(choices[0]);
    play.addEventListener('click', () => {
      wantsPlay = ours.paused;
      if (failed) {
        loaded = failed = false;
        errorText.hidden = true;
      }
      load();
      reconcile();
    });
    seek.addEventListener('input', () => {
      if (!Number.isFinite(ours.duration)) return;
      const requestedTime = seek.valueAsNumber / 1000 * ours.duration;
      clips.forEach(v => { v.currentTime = requestedTime; });
      paint();
    });
    clips.forEach(v => {
      v.addEventListener('loadeddata', () => {
        seek.disabled = !clips.every(clip => clip.readyState >= 2);
        paint();
      });
      v.addEventListener('canplay', reconcile);
      v.addEventListener('waiting', () => { if (!v.seeking && v.readyState < 3) pause(); });
      v.addEventListener('error', () => {
        failed = true;
        pause();
        errorText.textContent = 'This example could not load. Press play to retry.';
        errorText.hidden = false;
      });
    });
    ours.addEventListener('playing', () => {
      cancelAnimationFrame(frame);
      tick();
      updateButton();
    });
    ours.addEventListener('seeked', paint);
    ours.addEventListener('ended', () => {
      pause();
      clips.forEach(v => { v.currentTime = 0; });
      reconcile();
    });
    new ResizeObserver(paint).observe(canvas);
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      if (visible) load();
      reconcile();
    }).observe(stage);
    document.addEventListener('visibilitychange', reconcile);
    reducedMotion.addEventListener('change', () => {
      wantsPlay = !reducedMotion.matches;
      reconcile();
    });
  }
  document.querySelectorAll('.driving-section').forEach(setup);
})();
