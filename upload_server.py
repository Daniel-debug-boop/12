import http.server
import socketserver
import os
import cgi
import json
import time

PORT = 3000
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

HTML = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>KlangPipe Audio Upload</title>
<style>
body { font-family: sans-serif; background: #1a1b1e; color: #eee; padding: 20px; }
button { padding: 10px 20px; margin: 5px; font-size: 16px; cursor: pointer; }
#status { margin: 10px 0; color: #0f0; }
audio { margin: 10px 0; }
</style>
</head>
<body>
<h1>KlangPipe Audio Capture</h1>
<p>Record from your microphone, then upload to the cloud.</p>
<button id="recordBtn">Start Recording</button>
<button id="stopBtn" disabled>Stop Recording</button>
<div id="status">Idle</div>
<audio id="player" controls></audio>
<br>
<button id="uploadBtn" disabled>Upload to Cloud</button>
<div id="result"></div>
<script>
let mediaRecorder;
let chunks = [];
let blob = null;

const recordBtn = document.getElementById('recordBtn');
const stopBtn = document.getElementById('stopBtn');
const uploadBtn = document.getElementById('uploadBtn');
const status = document.getElementById('status');
const player = document.getElementById('player');
const result = document.getElementById('result');

recordBtn.onclick = async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
    chunks = [];
    mediaRecorder.ondataavailable = e => { if (e.data.size > 0) chunks.push(e.data); };
    mediaRecorder.onstop = () => {
      blob = new Blob(chunks, { type: 'audio/webm' });
      player.src = URL.createObjectURL(blob);
      uploadBtn.disabled = false;
      status.textContent = 'Recorded ' + (blob.size/1024).toFixed(1) + ' KB';
      stream.getTracks().forEach(t => t.stop());
    };
    mediaRecorder.start();
    recordBtn.disabled = true;
    stopBtn.disabled = false;
    status.textContent = 'Recording...';
  } catch (err) {
    status.textContent = 'Mic error: ' + err.message;
  }
};

stopBtn.onclick = () => {
  mediaRecorder.stop();
  recordBtn.disabled = false;
  stopBtn.disabled = true;
};

uploadBtn.onclick = async () => {
  if (!blob) return;
  status.textContent = 'Uploading...';
  const fd = new FormData();
  fd.append('file', blob, 'mic_recording.webm');
  try {
    const resp = await fetch('/upload', { method: 'POST', body: fd });
    const text = await resp.text();
    result.innerHTML = '<pre>' + text + '</pre>';
    status.textContent = 'Upload complete';
  } catch (err) {
    status.textContent = 'Upload error: ' + err.message;
  }
};
</script>
</body>
</html>
"""

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            self.wfile.write(HTML.encode())
        elif self.path == '/files':
            files = os.listdir(UPLOAD_DIR)
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(files).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == '/upload':
            content_type = self.headers.get('Content-Type', '')
            if 'multipart/form-data' in content_type:
                form = cgi.FieldStorage(fp=self.rfile, headers=self.headers, environ={'REQUEST_METHOD': 'POST', 'CONTENT_TYPE': content_type})
                file_item = form['file']
                if file_item.filename:
                    filename = "mic_%d_%s" % (int(time.time()), file_item.filename)
                    filepath = os.path.join(UPLOAD_DIR, filename)
                    with open(filepath, 'wb') as f:
                        f.write(file_item.file.read())
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/plain')
                    self.end_headers()
                    self.wfile.write(("Saved: %s (%d bytes)" % (filename, os.path.getsize(filepath))).encode())
                    return
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'No file uploaded')

    def log_message(self, format, *args):
        pass

with socketserver.TCPServer(("0.0.0.0", PORT), Handler) as httpd:
    print("Upload server on port %d" % PORT)
    httpd.serve_forever()
