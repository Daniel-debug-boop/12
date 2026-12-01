export default {
  async fetch(request) {
    // Simple SPA routing - serve index.html for any route
    if (request.method === 'GET' && request.headers.get('accept') !== 'text/html') {
      // For API calls or favicon, let the framework handle it
      return new Response('Not found', { status: 404 });
    }
    
    // For all other requests, serve the app
    const index = await fetch('index.html');
    const html = await index.text();
    return new Response(html, {
      headers: { 'content-type': 'text/html; charset=utf-8' }
    });
  }
};