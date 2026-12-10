/* Set appearance before CSS paints; theme controls work independently of auth. */
(() => {
  const media = window.matchMedia('(prefers-color-scheme: dark)');
  let preference = null;
  try { preference = localStorage.getItem('biteMonitorTheme'); } catch {}
  if (!['light', 'dark'].includes(preference)) preference = null;
  function apply() {
    const dark = preference ? preference === 'dark' : media.matches;
    document.documentElement.dataset.theme = dark ? 'dark' : 'light';
    const button = document.getElementById('theme-toggle');
    if (button) {
      button.title = `Switch to ${dark ? 'light' : 'dark'} mode`;
      button.setAttribute('aria-label', `Switch to ${dark ? 'light' : 'dark'} mode`);
    }
    window.dispatchEvent(new CustomEvent('themechange'));
  }
  apply();
  document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('theme-toggle').addEventListener('click', () => {
      preference = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      try { localStorage.setItem('biteMonitorTheme', preference); } catch {}
      apply();
    });
    apply();
  });
  media.addEventListener('change', () => { if (!preference) apply(); });
})();
