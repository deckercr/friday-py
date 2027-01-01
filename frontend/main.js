// Derived from the page's own origin rather than hardcoded, since this page
// is served directly by the backend it talks to — whatever host/protocol
// loaded the page is the right one to connect the WebSocket to.
const WS_PROTOCOL = window.location.protocol === "https:" ? "wss:" : "ws:";
const SERVER_URL = `${WS_PROTOCOL}//${window.location.host}/ws/session?client=browser`;
const SAMPLE_RATE = 16000;

const statusEl = document.getElementById("status");
const transcriptEl = document.getElementById("transcript");
const responseEl = document.getElementById("response");
const talkButton = document.getElementById("talk-button");

let socket = null;
let audioContext = null;
let scriptNode = null;
let micStream = null;
let recordedSamples = [];
let playbackContext = null;
// Rate of the audio that follows the latest response_text (32kHz voice server, 16kHz Piper).
let playbackSampleRate = SAMPLE_RATE;
let nextPlaybackTime = 0;
let recordingToken = 0;

function floatTo16BitPCM(float32Array) {
  const output = new Int16Array(float32Array.length);
  for (let i = 0; i < float32Array.length; i++) {
    const clamped = Math.max(-1, Math.min(1, float32Array[i]));
    output[i] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
  }
  return output;
}

function connect() {
  socket = new WebSocket(SERVER_URL);
  socket.binaryType = "arraybuffer";

  socket.onopen = () => {
    statusEl.textContent = "connected";
  };

  socket.onclose = () => {
    statusEl.textContent = "disconnected, retrying...";
    setTimeout(connect, 2000);
  };

  socket.onmessage = (event) => {
    if (typeof event.data === "string") {
      handleServerMessage(JSON.parse(event.data));
    } else {
      playAudioChunk(event.data);
    }
  };
}

function handleServerMessage(message) {
  if (message.type === "transcript") {
    transcriptEl.textContent = message.text;
    responseEl.textContent = "";
  } else if (message.type === "response_text") {
    responseEl.textContent += (responseEl.textContent ? " " : "") + message.text.replace(/\*\*(\(.+?\))\*\*/g, "$1");
    playbackSampleRate = message.sample_rate ?? SAMPLE_RATE;
  } else if (message.type === "error") {
    responseEl.textContent = `Error: ${message.message}`;
  }
}

function playAudioChunk(arrayBuffer) {
  if (playbackContext === null) {
    // The device's own rate: Web Audio resamples each buffer from its sentence's rate.
    playbackContext = new AudioContext();
    nextPlaybackTime = playbackContext.currentTime;
  }
  const int16 = new Int16Array(arrayBuffer);
  const float32 = new Float32Array(int16.length);
  for (let i = 0; i < int16.length; i++) {
    float32[i] = int16[i] / 0x8000;
  }
  const buffer = playbackContext.createBuffer(1, float32.length, playbackSampleRate);
  buffer.copyToChannel(float32, 0);
  const source = playbackContext.createBufferSource();
  source.buffer = buffer;
  source.connect(playbackContext.destination);
  const startAt = Math.max(nextPlaybackTime, playbackContext.currentTime);
  source.start(startAt);
  nextPlaybackTime = startAt + buffer.duration;
}

async function startRecording() {
  recordedSamples = [];
  const token = ++recordingToken;
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    statusEl.textContent = `mic error: ${err.message}`;
    return;
  }
  if (token !== recordingToken) {
    // The button was released (or another recording started) while we were
    // waiting for mic permission — discard this stream instead of starting.
    stream.getTracks().forEach((track) => track.stop());
    return;
  }
  micStream = stream;
  // Requesting a 16kHz context directly avoids hand-rolled resampling;
  // modern Chromium/Firefox honor this, but it is not guaranteed everywhere.
  audioContext = new AudioContext({ sampleRate: SAMPLE_RATE });
  const source = audioContext.createMediaStreamSource(micStream);
  scriptNode = audioContext.createScriptProcessor(4096, 1, 1);
  scriptNode.onaudioprocess = (event) => {
    const channelData = event.inputBuffer.getChannelData(0);
    recordedSamples.push(floatTo16BitPCM(channelData));
  };
  source.connect(scriptNode);
  scriptNode.connect(audioContext.destination);
}

function stopRecording() {
  recordingToken++;
  if (!audioContext) return;
  scriptNode.disconnect();
  audioContext.close();
  micStream.getTracks().forEach((track) => track.stop());
  audioContext = null;

  const totalLength = recordedSamples.reduce((sum, chunk) => sum + chunk.length, 0);
  const merged = new Int16Array(totalLength);
  let offset = 0;
  for (const chunk of recordedSamples) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }

  if (!socket || socket.readyState !== WebSocket.OPEN) {
    statusEl.textContent = "not connected; utterance dropped";
    return;
  }
  socket.send(merged.buffer);
  socket.send(JSON.stringify({ type: "end_utterance" }));
}

talkButton.addEventListener("mousedown", startRecording);
window.addEventListener("mouseup", stopRecording);
talkButton.addEventListener("touchstart", (e) => {
  e.preventDefault();
  startRecording();
});
talkButton.addEventListener("touchend", (e) => {
  e.preventDefault();
  stopRecording();
});
talkButton.addEventListener("touchcancel", (e) => {
  e.preventDefault();
  stopRecording();
});
talkButton.addEventListener("keydown", (e) => {
  if ((e.key === "Enter" || e.key === " ") && !e.repeat) startRecording();
});
talkButton.addEventListener("keyup", (e) => {
  if (e.key === "Enter" || e.key === " ") stopRecording();
});

connect();
