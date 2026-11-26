/* Each comparison uses the rendered clip as its playback clock. */
(() => {
  'use strict';
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const mediaRoot = 'assets/driving-demos/';
  const timeLabel = seconds => Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0');

  function setup(section) {
    const stage = section.querySelector('.driving-stage');
    const canvas = stage.querySelector('canvas');
    const source = stage.querySelector('video[data-track="source"]');
    const ours = stage.querySelector('video[data-track="ours"]');
    const clips = [ours, source];
    const play = section.querySelector('.demo-play');
    const seek = section.querySelector('.demo-seek');
    const errorText = section.querySelector('.demo-error');
    const choices = [...section.querySelectorAll('[data-example]')];
    let example, visible = false, loaded = false, failed = false;
    let scrubbing = false;
    let wantsPlay = !reducedMotion.matches, generation = 0, starting = false, frame = 0;

    function paint() {
      const time = ours.currentTime;
      const duration = ours.duration;
      window.drawDrivingTrajectory(canvas, example, time, duration);
      if (seek.disabled || !Number.isFinite(duration)) return;
      if (!scrubbing) seek.value = time;
      seek.style.setProperty('--played', (seek.valueAsNumber / duration * 100) + '%');
      seek.setAttribute('aria-valuetext', timeLabel(seek.valueAsNumber) + ' of ' + timeLabel(duration));
    }

    function syncDuration() {
      seek.disabled = !clips.every(v => Number.isFinite(v.duration) && v.duration > 0);
      if (!seek.disabled) seek.max = ours.duration;
      paint();
    }

    function seekPair(time) {
      clips.forEach(v => { v.currentTime = time; });
      paint();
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
      if (!visible || document.hidden || !wantsPlay || failed || scrubbing) return pause();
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
      scrubbing = false;
      example = button.dataset.example;
      choices.forEach(choice => choice.setAttribute('aria-pressed', String(choice === button)));
      failed = loaded = false;
      errorText.hidden = true;
      seek.disabled = true;
      seek.value = 0;
      seek.style.setProperty('--played', '0%');
      seek.removeAttribute('aria-valuetext');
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
      if (wantsPlay && ours.ended && !seek.disabled) seekPair(0);
      reconcile();
    });
    seek.addEventListener('pointerdown', event => {
      if (event.button !== 0 || !event.isPrimary) return;
      scrubbing = true;
      pause();
    });
    seek.addEventListener('input', () => seekPair(seek.valueAsNumber));
    function finishScrub() {
      if (!scrubbing) return;
      scrubbing = false;
      reconcile();
    }
    window.addEventListener('pointerup', finishScrub);
    window.addEventListener('pointercancel', finishScrub);
    clips.forEach(v => {
      v.addEventListener('loadedmetadata', syncDuration);
      v.addEventListener('durationchange', syncDuration);
      v.addEventListener('loadeddata', paint);
      v.addEventListener('canplay', reconcile);
      v.addEventListener('waiting', () => { if (!v.seeking && v.readyState < 3) pause(); });
      v.addEventListener('error', () => {
        failed = true;
        seek.disabled = true;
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
      if (choices.find(choice => choice.dataset.example === example).hasAttribute('data-stop-at-end')) {
        wantsPlay = false;
        pause();
        source.currentTime = ours.duration;
        paint();
        return;
      }
      if (!wantsPlay || scrubbing) return;
      pause();
      seekPair(0);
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
