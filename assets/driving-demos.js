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
    const clock = section.querySelector('.demo-time');
    const jump = section.querySelector('.demo-jump');
    const totalLabel = section.querySelector('.demo-total');
    const errorText = section.querySelector('.demo-error');
    const choices = [...section.querySelectorAll('[data-example]')];
    section.style.setProperty('--example-count', choices.length);
    section.style.setProperty('--example-columns', Math.min(6, choices.length));
    let example, visible = false, loaded = false, failed = false;
    let scrubbing = false;
    let pendingSeek = null;
    let wantsPlay = !reducedMotion.matches, generation = 0, starting = false, frame = 0;

    function paint() {
      const time = pendingSeek ?? ours.currentTime;
      const duration = ours.duration;
      if (clock) {
        const total = Number.isFinite(duration) && loaded ? duration : Number(choices.find(choice => choice.dataset.example === example)?.dataset.duration || 0);
        if (jump) {
          if (document.activeElement !== jump) jump.value = (loaded ? time : 0).toFixed(1);
          totalLabel.textContent = '/ ' + Number(total.toFixed(2)) + ' s';
          clock.title = 'Enter a time in seconds and press Enter to jump';
        } else {
          clock.textContent = timeLabel(loaded ? time : 0) + ' / ' + timeLabel(Math.ceil(total));
        }
      }
      window.drawDrivingTrajectory(canvas, example, time, duration);
      seek.setAttribute('aria-busy', String(pendingSeek !== null));
      if (seek.disabled || !Number.isFinite(duration)) return;
      if (!scrubbing) seek.value = time;
      seek.style.setProperty('--played', (seek.valueAsNumber / duration * 100) + '%');
      seek.setAttribute('aria-valuetext', timeLabel(seek.valueAsNumber) + ' of ' + timeLabel(duration));
      seek.title = seek.valueAsNumber.toFixed(1) + ' s / ' + Number(duration.toFixed(2)) + ' s';
    }

    function syncDuration() {
      seek.disabled = !clips.every(v => Number.isFinite(v.duration) && v.duration > 0);
      if (!seek.disabled) seek.max = ours.duration;
      if (jump) {
        jump.disabled = seek.disabled;
        if (!seek.disabled) jump.max = ours.duration;
      }
      paint();
    }

    function seekPair(time) {
      if (seek.disabled || !Number.isFinite(time)) return;
      const target = Math.max(0, Math.min(time, ...clips.map(v => v.duration)));
      pendingSeek = target;
      pause();
      seek.value = target;
      clips.forEach(v => {
        if (Math.abs(v.currentTime - target) > .001) v.currentTime = target;
      });
      paint();
      settleSeek();
    }

    function settleSeek() {
      if (pendingSeek === null || clips.some(v => v.seeking || v.readyState < 2 || Math.abs(v.currentTime - pendingSeek) > .025)) return;
      pendingSeek = null;
      paint();
      reconcile();
    }

    function updateButton() {
      const playing = !ours.paused || (pendingSeek !== null && wantsPlay);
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
      if (!visible || document.hidden || !wantsPlay || failed || scrubbing || pendingSeek !== null || clips.some(v => v.seeking)) return pause();
      if (starting || clips.every(v => !v.paused) || clips.some(v => v.readyState < 3)) return;
      if (Math.abs(source.currentTime - ours.currentTime) > .025) {
        seekPair(ours.currentTime);
        return;
      }
      const revision = ++generation;
      starting = true;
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
      const version = choices.find(choice => choice.dataset.example === example)?.dataset.mediaVersion;
      clips.forEach(v => {
        v.preload = 'auto';
        const path = mediaRoot + example + '-' + v.dataset.track + '.mp4';
        v.src = version ? path + '?v=' + encodeURIComponent(version) : path;
        v.load();
      });
    }

    function select(button) {
      if (example === button.dataset.example) return;
      const shouldLoad = visible || loaded;
      pause();
      scrubbing = false;
      pendingSeek = null;
      example = button.dataset.example;
      choices.forEach(choice => choice.setAttribute('aria-pressed', String(choice === button)));
      failed = loaded = false;
      errorText.hidden = true;
      seek.disabled = true;
      if (jump) jump.disabled = true;
      seek.value = 0;
      seek.style.setProperty('--played', '0%');
      seek.removeAttribute('aria-valuetext');
      if (shouldLoad) load();
      paint();
    }

    choices.forEach(button => button.addEventListener('click', () => select(button)));
    select(choices[0]);
    play.addEventListener('click', () => {
      wantsPlay = !play.classList.contains('is-playing');
      if (failed) {
        loaded = failed = false;
        pendingSeek = null;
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
    if (jump) {
      function jumpToSecond() {
        const time = jump.valueAsNumber;
        if (!Number.isFinite(time)) {
          jump.value = (pendingSeek ?? ours.currentTime).toFixed(1);
          return;
        }
        seekPair(time);
        jump.value = (pendingSeek ?? ours.currentTime).toFixed(1);
      }
      jump.addEventListener('change', jumpToSecond);
      jump.addEventListener('keydown', event => {
        if (event.key !== 'Enter') return;
        event.preventDefault();
        jumpToSecond();
        jump.blur();
      });
    }
    function finishScrub() {
      if (!scrubbing) return;
      scrubbing = false;
      reconcile();
    }
    window.addEventListener('pointerup', finishScrub);
    window.addEventListener('pointercancel', finishScrub);
    seek.addEventListener('lostpointercapture', finishScrub);
    clips.forEach(v => {
      v.addEventListener('loadedmetadata', syncDuration);
      v.addEventListener('durationchange', syncDuration);
      v.addEventListener('loadeddata', paint);
      v.addEventListener('seeked', () => { settleSeek(); paint(); reconcile(); });
      v.addEventListener('canplay', () => { settleSeek(); reconcile(); });
      v.addEventListener('waiting', () => { if (!v.seeking && v.readyState < 3) pause(); });
      v.addEventListener('error', () => {
        failed = true;
        pendingSeek = null;
        scrubbing = false;
        seek.disabled = true;
        if (jump) jump.disabled = true;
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
    ours.addEventListener('ended', () => {
      if (pendingSeek !== null || scrubbing) return;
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
