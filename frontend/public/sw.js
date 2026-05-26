const CACHE_NAME = "agriai-v2";

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => {
      return cache.addAll(["/", "/manifest.json"]);
    })
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((cacheNames) => {
      return Promise.all(
        cacheNames
          .filter((name) => name !== CACHE_NAME)
          .map((name) => caches.delete(name))
      );
    })
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;

  // Bypass cache completely for Next.js hot-reloading (development)
  if (event.request.url.includes("/_next/webpack-hmr")) return;

  event.respondWith(
    // ALWAYS try the network first so users get the latest code and API responses
    fetch(event.request)
      .then((response) => {
        // Clone the response before putting it in the cache
        const clonedResponse = response.clone();
        
        // Cache the successful network response for offline use later
        caches.open(CACHE_NAME).then((cache) => {
          cache.put(event.request, clonedResponse);
        });
        
        return response;
      })
      .catch(() => {
        // ONLY if the network fails (offline), fall back to the cache
        return caches.match(event.request);
      })
  );
});
