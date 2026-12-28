/* Page and scripts: newest from the internet, the saved copy when offline.
   Large files that never change (models, sounds, libraries): saved copy first.
   When one of those files changes, raise BIG so devices fetch it again. Songs are not kept here. */
const APP = 'app', BIG = 'big-1';
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil((async () => {
  for (const k of await caches.keys()) if (k !== APP && k !== BIG) await caches.delete(k);
  await self.clients.claim();
})()));
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || !(u.origin === location.origin || /(^|\.)fonts\.(googleapis|gstatic)\.com$/.test(u.hostname))) return;
  const big = /\/(models|lib)\//.test(u.pathname) || u.hostname === 'fonts.gstatic.com';
  e.respondWith((async () => {
    const c = await caches.open(big ? BIG : APP), have = await c.match(e.request, { ignoreSearch: true });
    if (big && have) return have;
    try {
      const r = await fetch(big || u.origin !== location.origin ? e.request : new Request(e.request.url, { cache: 'no-cache' }));
      if (r.ok || r.type === 'opaque') e.waitUntil(c.put(e.request, r.clone()).catch(() => {}));
      return r;
    } catch (x) { if (have) return have; throw x; }
  })());
});
