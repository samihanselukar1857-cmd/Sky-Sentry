const MODEL_URL = '/evaluation/logistic_regression.json';
const WINDOW_SIZE = 22050;
const MATCH_THRESHOLD = 0.59;
const POSITIVE_WINDOW_LIMIT = 3;

const els = {
  toggle: document.querySelector('#toggleButton'), icon: document.querySelector('#buttonIcon'), buttonText: document.querySelector('#buttonText'),
  status: document.querySelector('#systemStatus'), probability: document.querySelector('#probability'), gauge: document.querySelector('.gauge-ring'),
  resultText: document.querySelector('#resultText'), resultDetail: document.querySelector('#resultDetail'), sampleRate: document.querySelector('#sampleRate'),
  rms: document.querySelector('#rms'), zcr: document.querySelector('#zcr'), windows: document.querySelector('#windows'), alerts: document.querySelector('#alertsCount'),
  eventList: document.querySelector('#eventList'), micStatus: document.querySelector('#micStatus'), canvas: document.querySelector('#waveform'),
};

let model;
let context;
let source;
let processor;
let active = false;
let buffer = new Float32Array();
let windowCount = 0;
let alertCount = 0;
let events = [];
let latestRfSample = null;
let latestDeviceRfSample = null;
let rfSensorConnected = false;
let recentAcousticPredictions = [];

function hasFreshRfSample() {
  if (!rfSensorConnected || !latestRfSample?.timestamp) return false;
  const ageMs = Date.now() - Date.parse(latestRfSample.timestamp);
  return ageMs >= 0 && ageMs <= 5000;
}

fetch(MODEL_URL).then(r => {
  if (!r.ok) throw new Error('Could not load baseline model');
  return r.json();
}).then(saved => {
  model = saved;
  els.resultDetail.textContent = 'Baseline loaded. Connect both sensors before a drone answer can be produced.';
}).catch(error => {
  els.resultDetail.textContent = error.message;
});

function sigmoid(value) {
  const bounded = Math.max(-30, Math.min(30, value));
  return 1 / (1 + Math.exp(-bounded));
}

function extractFeatures(samples) {
  const n = samples.length;
  let sum = 0, square = 0, absolute = 0, crossings = 0, peak = 0;
  const scales = new Float64Array(8);
  const scaleN = new Uint32Array(8);

  for (let i = 0; i < n; i++) {
    const value = samples[i];
    sum += value;
    square += value * value;
    absolute += Math.abs(value);
    peak = Math.max(peak, Math.abs(value));
    if (i && (samples[i] >= 0) !== (samples[i - 1] >= 0)) crossings++;
  }

  for (let k = 0; k < 8; k++) {
    const stride = 1 << k;
    for (let i = stride; i < n; i += stride) {
      const difference = samples[i] - samples[i - stride];
      scales[k] += difference * difference;
      scaleN[k]++;
    }
  }

  const rms = Math.sqrt(square / n);
  return [
    rms,
    Math.log10(rms + 1e-8),
    absolute / n,
    peak,
    crossings / Math.max(1, n - 1),
    ...Array.from(scales, (value, k) => Math.log10(value / Math.max(1, scaleN[k]) + 1e-14)),
  ];
}

function predict(features) {
  const scaled = features.map((value, index) => (value - model.scaler.mean[index]) / model.scaler.sd[index]);
  let score = model.weights[scaled.length];
  for (let i = 0; i < scaled.length; i++) score += scaled[i] * model.weights[i];
  return sigmoid(score);
}

function isUsableAcousticWindow(features) {
  const rms = features[0];
  const zeroCrossingRate = features[4];
  if (!Number.isFinite(rms) || !Number.isFinite(zeroCrossingRate)) return false;
  if (rms < 0.003 || rms > 0.35) return false;
  if (zeroCrossingRate < 0.001 || zeroCrossingRate > 0.49) return false;

  const scaled = features.map((value, index) => (value - model.scaler.mean[index]) / model.scaler.sd[index]);
  const squaredDistance = scaled.reduce((total, value) => total + value * value, 0);
  const meanSquaredDistance = squaredDistance / scaled.length;
  return meanSquaredDistance < 12;
}

function appendSamples(incoming) {
  const combined = new Float32Array(buffer.length + incoming.length);
  combined.set(buffer);
  combined.set(incoming, buffer.length);
  buffer = combined;

  while (buffer.length >= WINDOW_SIZE) {
    const window = buffer.slice(0, WINDOW_SIZE);
    buffer = buffer.slice(WINDOW_SIZE);
    analyzeWindow(window);
  }
}

function analyzeWindow(samples) {
  if (!model) return;
  windowCount++;
  const features = extractFeatures(samples);
  const usableWindow = isUsableAcousticWindow(features);
  const acousticProbability = usableWindow ? predict(features) : 0;
  const rfAgeMs = latestRfSample ? Date.now() - Date.parse(latestRfSample.timestamp) : Infinity;
  const rfFresh = rfSensorConnected && rfAgeMs >= 0 && rfAgeMs <= 5000;
  const rfProbability = rfFresh ? latestRfSample.rf_probability : null;

  let combinedProbability = rfFresh ? Math.sqrt(acousticProbability * rfProbability) : 0;
  let matchMode = 'Sensor data incomplete';
  if (rfFresh) {
    matchMode = 'Acoustic + RF';
  }

  recentAcousticPredictions.push(acousticProbability >= model.threshold);
  recentAcousticPredictions = recentAcousticPredictions.slice(-POSITIVE_WINDOW_LIMIT);
  const positiveWindows = recentAcousticPredictions.filter(Boolean).length;
  const temporalConsensus = positiveWindows >= 2;

  const matchesBaseline = usableWindow && temporalConsensus;
  const matchesCombined = rfFresh
    ? matchesBaseline && rfProbability >= 0.59
    : matchesBaseline;
  const now = new Date();

  els.windows.textContent = String(windowCount);
  els.rms.textContent = features[0].toFixed(4);
  els.zcr.textContent = features[4].toFixed(4);
  els.probability.textContent = `${Math.round(combinedProbability * 100)}%`;
  els.gauge.style.setProperty('--probability', `${combinedProbability * 360}deg`);

  if (!active) {
    els.resultText.textContent = 'No — monitoring stopped';
    els.resultDetail.textContent = 'Connect and start the microphone, then enable RF capture.';
    els.resultText.className = 'background';
  } else if (!rfFresh) {
    els.resultText.textContent = 'No — calibrated RF required';
    els.resultDetail.textContent = latestDeviceRfSample
      ? `Microphone is active and the fallback adapter sees ${latestDeviceRfSample.frequency_mhz} MHz on channel ${latestDeviceRfSample.channel}. A calibrated RF drone probability is still required.`
      : 'Microphone is active, but no RF frequency sensor is available.';
    els.resultText.className = 'match';
  } else if (matchesCombined) {
    alertCount++;
    els.alerts.textContent = `${alertCount} alert${alertCount === 1 ? '' : 's'}`;
    els.resultText.textContent = 'Yes — drone detected';
    els.resultDetail.textContent = rfFresh
      ? `Acoustic ${Math.round(acousticProbability * 100)}%, RF ${Math.round(rfProbability * 100)}%. Both fresh evidence streams crossed their thresholds.`
      : `Acoustic probability crossed the saved ${model.threshold.toFixed(2)} threshold. No fresh RF evidence is available.`;
    els.resultText.className = 'match';
  } else {
    els.resultText.textContent = 'No — drone not detected';
    els.resultDetail.textContent = rfFresh
      ? !usableWindow
        ? 'Window rejected as silence, clipping, or out-of-corpus audio. No drone answer was produced.'
        : `Combined check did not pass. Acoustic ${Math.round(acousticProbability * 100)}%; RF ${Math.round(rfProbability * 100)}%.`
      : `The live acoustic window remained below the saved ${model.threshold.toFixed(2)} threshold. ${matchMode}.`;
    els.resultText.className = 'background';
  }

  events.unshift({ time: now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }), probability: combinedProbability, matchesBaseline: matchesCombined });
  events = events.slice(8);
  renderEvents();
}

function renderEvents() {
  if (!events.length) return;
  els.eventList.innerHTML = events.map(event => `
    <div class="event">
      <small>${event.time}</small>
      <strong class="${event.matchesBaseline ? 'alert' : ''}">${event.matchesBaseline ? 'Yes — drone' : 'No — background'}</strong>
      <span class="prob">${Math.round(event.probability * 100)}%</span>
    </div>`).join('');
}

function drawWaveform(analyser) {
  if (!active) return;
  const canvas = els.canvas;
  const ctx = canvas.getContext('2d');
  const data = new Uint8Array(analyser.fftSize);

  function frame() {
    if (!active) return;
    analyser.getByteTimeDomainData(data);
    ctx.fillStyle = '#fbfcfd';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = '#267ca5';
    ctx.lineWidth = 2;
    ctx.beginPath();
    const step = canvas.width / data.length;
    for (let i = 0; i < data.length; i++) {
      const x = i * step;
      const y = (data[i] - 128) / 128 * canvas.height * 0.42 + canvas.height / 2;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    requestAnimationFrame(frame);
  }

  frame();
}

async function startMonitoring() {
  if (!model) throw new Error('The baseline model is still loading');
  context = new AudioContext({ sampleRate: WINDOW_SIZE });
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    video: false,
  });

  source = context.createMediaStreamSource(stream);
  const analyser = context.createAnalyser();
  analyser.fftSize = 2048;
  source.connect(analyser);

  processor = context.createScriptProcessor(4096, 1, 1);
  processor.onaudioprocess = event => appendSamples(event.inputBuffer.getChannelData(0));
  analyser.connect(processor);
  processor.connect(context.destination);

  active = true;
  els.status.className = 'status status-live';
  els.status.innerHTML = '<span></span><strong>Live</strong>';
  els.micStatus.textContent = 'Connected · 22050 Hz';
  els.sampleRate.textContent = '22050 Hz';
  els.icon.textContent = '■';
  els.buttonText.textContent = 'Stop monitoring';
  const rfFresh = hasFreshRfSample();
  els.resultText.textContent = rfFresh ? 'Analyzing all sensors' : 'No — RF sensor required';
  els.resultText.className = '';
  els.resultDetail.textContent = rfFresh
    ? 'Analyzing acoustic and RF evidence together.'
    : 'Connect the TL-WN722N and start its capture bridge before a drone answer can be produced.';
  drawWaveform(analyser);
}

function stopMonitoring() {
  active = false;
  if (processor) { processor.disconnect(); processor.onaudioprocess = null; }
  if (source) { source.disconnect(); source.mediaStream.getTracks().forEach(track => track.stop()); }
  if (context) context.close();
  context = source = processor = null;
  buffer = new Float32Array();
  els.status.className = 'status status-offline';
  els.status.innerHTML = '<span></span><strong>Offline</strong>';
  els.micStatus.textContent = 'Not connected';
  els.icon.textContent = '▶';
  els.buttonText.textContent = 'Start monitoring';
  els.resultText.textContent = 'Monitoring stopped';
  els.resultText.className = '';
  els.resultDetail.textContent = 'Start again to analyze live microphone audio.';
}

els.toggle.addEventListener('click', async () => {
  if (active) {
    stopMonitoring();
    return;
  }
  try {
    await startMonitoring();
  } catch (error) {
    els.resultText.textContent = 'Microphone unavailable';
    els.resultDetail.textContent = error.message;
  }
});

function connectRfTelemetry() {
  const rfStatus = document.querySelector('#rfStatus');
  const source = new EventSource('/api/rf/events');

  source.onmessage = event => {
    const status = JSON.parse(event.data);
    latestRfSample = status.rfSample || null;
    latestDeviceRfSample = status.deviceRfSample || null;
    rfSensorConnected = Boolean(status.adapterDetected || status.deviceRfSample || latestRfSample);
    if (status.error) {
      rfStatus.textContent = status.error;
      return;
    }

    const interfaceData = status.interfaces?.find(item => item.available && item.state);
    if (status.rfSample) {
      const rf = status.rfSample;
      rfStatus.textContent = `${Number(rf.frequency_mhz).toFixed(1)} MHz · ${rf.rssi_dbm} dBm · calibrated RF ${Math.round(rf.rf_probability * 100)}%`;
    } else if (status.deviceRfSample) {
      const rf = status.deviceRfSample;
      rfStatus.textContent = `Adapter · ${rf.frequency_mhz} MHz · Ch ${rf.channel} · ${rf.rssi_dbm ?? '--'} dBm`;
    } else if (status.adapterDetected) {
      rfStatus.textContent = `${status.adapter.name} · waiting for RF frequency data`;
    } else if (interfaceData) {
      rfStatus.textContent = `${interfaceData.ssid || 'Wi-Fi'} · ${interfaceData.signalPercent ?? '--'}% · Ch ${interfaceData.channel ?? '--'} · TL-WN722N absent`;
    } else {
      rfStatus.textContent = 'TL-WN722N not detected';
    }
  };

  source.onerror = () => {
    rfStatus.textContent = 'Backend telemetry unavailable';
  };
}

connectRfTelemetry();
