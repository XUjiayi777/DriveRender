/* Navigation, hero and citation controls. */
(() => {
  'use strict';
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

  /* ---------------- chrome ---------------- */
  const nav = $('#nav');
  const darkSections = $$('.dark');
  const onScroll = () => {
    nav.classList.toggle('is-scrolled', window.scrollY > 8);
    const y = nav.offsetHeight / 2;
    nav.classList.toggle('is-dark', darkSections.some(s => { const r = s.getBoundingClientRect(); return r.top <= y && r.bottom > y; }));
  };
  window.addEventListener('scroll', onScroll, { passive: true }); onScroll();
  const toggle = $('.nav-toggle'), links = $('#nav-links');
  toggle.addEventListener('click', () => {
    const open = toggle.getAttribute('aria-expanded') !== 'true';
    toggle.setAttribute('aria-expanded', String(open)); links.classList.toggle('is-open', open);
  });
  links.addEventListener('click', e => { if (e.target.closest('a')) { toggle.setAttribute('aria-expanded', 'false'); links.classList.remove('is-open'); } });

  // each link lists the section ids it covers
  const navLinks = $$('[data-sections]', links);
  const covers = a => (a.dataset.sections || a.hash.slice(1)).split(/\s+/);
  const sectionSpy = new IntersectionObserver(entries => entries.forEach(entry => {
    if (entry.isIntersecting) navLinks.forEach(a => a.classList.toggle('is-active', covers(a).includes(entry.target.id)));
  }), { rootMargin: '-45% 0px -50% 0px' });
  [...new Set(navLinks.flatMap(covers))].map(id => document.getElementById(id)).filter(Boolean).forEach(s => sectionSpy.observe(s));

  const reveal = new IntersectionObserver(entries => entries.forEach(entry => {
    if (entry.isIntersecting) { entry.target.classList.add('is-in'); reveal.unobserve(entry.target); }
  }), { rootMargin: '0px 0px -8% 0px', threshold: .08 });
  $$('.reveal').forEach(el => reveal.observe(el));

  const scene = $('#drive-scene');
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const updateSceneMotion = () => {
    scene.autoplay = !reducedMotion.matches;
    if (reducedMotion.matches) scene.pause();
    else scene.play().catch(() => {});
  };
  reducedMotion.addEventListener('change', updateSceneMotion);
  updateSceneMotion();

  $$('.copy').forEach(btn => btn.addEventListener('click', async () => {
    const text = $(btn.dataset.copy).textContent;
    try { await navigator.clipboard.writeText(text); btn.textContent = 'Copied'; }
    catch { const r = document.createRange(); r.selectNodeContents($(btn.dataset.copy)); const s = getSelection(); s.removeAllRanges(); s.addRange(r); btn.textContent = 'Selected'; }
    setTimeout(() => { btn.textContent = 'Copy'; }, 1600);
  }));
})();
