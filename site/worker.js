/**
 * SPA worker for the AIVoice site.
 *
 * Static files come from the assets binding. A navigation request that matches
 * no file falls back to index.html so deep links and client-side routes work,
 * while an asset request keeps its real 404 — a missing .js file must not come
 * back as HTML, or the browser reports a syntax error instead of a missing file.
 */
export default {
  async fetch(request, env) {
    const asset = await env.ASSETS.fetch(request);
    if (asset.status !== 404) return asset;

    const wantsHtml =
      request.method === "GET" &&
      (request.headers.get("accept") || "").includes("text/html");
    if (!wantsHtml) return asset;

    const url = new URL(request.url);
    url.pathname = "/index.html";
    url.search = "";
    return env.ASSETS.fetch(new Request(url.toString(), request));
  },
};
