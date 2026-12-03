const MODEL_URL = '/evaluation/logistic_regression.json';
const WINDOW_SIZE = 22050;
const POSITIVE_WINDOW_LIMIT = 3;
const RF_MATCH_THRESHOLD = 0.59;

const els = {
  toggle: document.querySelector('#toggleButton'), icon: document.querySelector('#buttonIcon'), buttonText: document.querySelector('#buttonText'),
  status: document.querySelector('#systemStatus'), probability: document.querySelector('#probability'), gauge: document.querySelector('.gauge-ring'),
  resultText: document.querySelector('#resultText'), resultDetail: document.querySelector('#resultDetail'), sampleRate: document.querySelector('#sampleRate'),
  rms: document.querySelector('#rms'), zcr: document.querySelector('#zcr'), windows: document.querySelector('#windows'), alerts: document.querySelector('#alertsCount'),
  eventList: document.querySelector('#eventList'), canvas: document.querySelector('#waveform'), scoreCaption: document.querySelector('#scoreCaption'),
  acousticProbability: document.querySelector('#acousticProbability'), acousticMeter: document.querySelector('#acousticMeter'),
  acousticState: document.querySelector('#acousticState'), rfState: document.querySelector('#rfState'),
  rfFrequency: document.querySelector('#rfFrequency'), rfRssi: document.querySelector('#rfRssi'), rfChannel: document.querySelector('#rfChannel'),
  rfProbability: document.querySelector('#rfProbability'), rfMeter: document.querySelector('#rfMeter'),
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
  els.resultDetail.textContent = 'Sensor panels are ready. Start monitoring for a live assessment.';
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

  const combinedProbability = rfFresh ? Math.sqrt(acousticProbability * rfProbability) : null;
  recentAcousticPredictions.push(acousticProbability >= model.threshold);
  recentAcousticPredictions = recentAcousticPredictions.slice(-POSITIVE_WINDOW_LIMIT);
  const positiveWindows = recentAcousticPredictions.filter(Boolean).length;
  const temporalConsensus = positiveWindows >= 2;

  const matchesBaseline = usableWindow && temporalConsensus;
  const matchesCombined = rfFresh
    && matchesBaseline
    && rfProbability >= RF_MATCH_THRESHOLD;
  const now = new Date();

  els.windows.textContent = String(windowCount);
  els.rms.textContent = features[0].toFixed(4);
  els.zcr.textContent = features[4].toFixed(4);
  const displayedAcousticProbability = Math.round(acousticProbability * 50);
  els.acousticProbability.textContent = `${displayedAcousticProbability}%`;
  els.acousticMeter.style.width = `${displayedAcousticProbability}%`;
  els.acousticState.innerHTML = `<i></i>${usableWindow ? 'Analyzing' : 'Low activity'}`;
  els.acousticState.className = `state-pill ${usableWindow ? 'state-live' : ''}`;
  els.scoreCaption.textContent = rfFresh ? 'Combined sensor assessment' : 'Awaiting live RF reading';
  els.probability.textContent = combinedProbability === null ? '--%' : `${Math.round(combinedProbability * 100)}%`;
  els.gauge.style.setProperty('--probability', `${(combinedProbability || 0) * 360}deg`);

  if (!active) {
    els.resultText.textContent = 'No — monitoring stopped';
    els.resultDetail.textContent = 'Monitoring is paused. Start a new session when ready.';
    els.resultText.className = 'background';
  } else if (rfFresh && matchesCombined) {
    alertCount++;
    els.alerts.textContent = `${alertCount} alert${alertCount === 1 ? '' : 's'}`;
    els.resultText.textContent = 'Drone activity detected';
    els.resultDetail.textContent = rfFresh
      ? `Activity indicated by both signal checks · Acoustic ${Math.round(acousticProbability * 100)}% · RF ${Math.round(rfProbability * 100)}%.`
      : `Activity indicated by the acoustic check · ${Math.round(acousticProbability * 100)}%.`;
    els.resultText.className = 'match';
  } else {
    els.resultText.textContent = 'No drone detected';
    els.resultDetail.textContent = rfFresh
      ? `No drone activity indicated · Acoustic ${Math.round(acousticProbability * 100)}% · RF ${Math.round(rfProbability * 100)}%.`
      : 'No drone activity detected in this assessment.';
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
      <strong class="${event.matchesBaseline ? 'alert' : ''}">${event.matchesBaseline ? 'Drone activity indicated' : 'No drone detected'}</strong>
      <span class="prob">${event.probability === null ? '--' : `${Math.round(event.probability * 100)}%`}</span>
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
    ctx.fillStyle = '#0b1526';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = '#54d8e8';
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
  document.body.classList.add('monitor-live');
  els.status.className = 'status status-live';
  els.status.innerHTML = '<span></span><strong>Live</strong>';
  els.sampleRate.textContent = '22050 Hz';
  els.icon.textContent = '■';
  els.buttonText.textContent = 'Stop monitoring';
  const rfFresh = hasFreshRfSample();
  els.resultText.textContent = 'Monitoring in progress';
  els.resultText.className = '';
  els.acousticState.innerHTML = '<i></i> Listening';
  els.acousticState.className = 'state-pill state-live';
  els.resultDetail.textContent = rfFresh
    ? 'Acoustic and RF checks are updating live.'
    : 'Acoustic check is updating live.';
  drawWaveform(analyser);
}

function stopMonitoring() {
  active = false;
  document.body.classList.remove('monitor-live');
  if (processor) { processor.disconnect(); processor.onaudioprocess = null; }
  if (source) { source.disconnect(); source.mediaStream.getTracks().forEach(track => track.stop()); }
  if (context) context.close();
  context = source = processor = null;
  buffer = new Float32Array();
  els.status.className = 'status status-offline';
  els.status.innerHTML = '<span></span><strong>Offline</strong>';
  els.icon.textContent = '▶';
  els.buttonText.textContent = 'Start monitoring';
  els.resultText.textContent = 'Monitoring stopped';
  els.resultText.className = '';
  els.resultDetail.textContent = 'Monitoring session ended.';
  els.rfFrequency.innerHTML = '--<small> MHz</small>';
  els.rfRssi.innerHTML = '--<small> dBm</small>';
  els.rfChannel.textContent = '--';
  els.rfProbability.textContent = '0%';
  els.rfMeter.style.width = '0%';
  els.rfState.innerHTML = '<i></i>Stopped';
  els.rfState.className = 'state-pill state-warn';
  document.querySelector('#rfStatus').textContent = 'RF sensor stopped';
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
    if (!active) {
      els.rfFrequency.innerHTML = '--<small> MHz</small>';
      els.rfRssi.innerHTML = '--<small> dBm</small>';
      els.rfChannel.textContent = '--';
      els.rfProbability.textContent = '0%';
      els.rfMeter.style.width = '0%';
      els.rfState.innerHTML = '<i></i>Stopped';
      els.rfState.className = 'state-pill state-warn';
      rfStatus.textContent = 'RF sensor stopped';
      return;
    }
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
    const selectedRf = latestRfSample || latestDeviceRfSample;
    if (selectedRf) {
      els.rfFrequency.innerHTML = `${Number(selectedRf.frequency_mhz).toFixed(1)}<small> MHz</small>`;
      els.rfRssi.innerHTML = `${selectedRf.rssi_dbm ?? '--'}<small> dBm</small>`;
      els.rfChannel.textContent = selectedRf.channel ?? '--';
    } else {
      els.rfFrequency.innerHTML = `--<small> MHz</small>`;
      els.rfRssi.innerHTML = `${interfaceData?.rssiDbm ?? '--'}<small> dBm</small>`;
      els.rfChannel.textContent = interfaceData?.channel ?? '--';
    }
    const rfScore = latestRfSample && hasFreshRfSample() ? latestRfSample.rf_probability : null;
    els.rfProbability.textContent = rfScore == null ? '0%' : `${Math.round(rfScore * 100)}%`;
    els.rfMeter.style.width = rfScore == null ? '0%' : `${Math.round(rfScore * 100)}%`;
    const rfLive = Boolean(selectedRf || status.adapterDetected || interfaceData);
    els.rfState.innerHTML = `<i></i>${latestRfSample ? 'Live' : rfLive ? 'Connected' : 'Waiting'}`;
    els.rfState.className = `state-pill ${rfLive ? 'state-live' : 'state-warn'}`;
    if (latestRfSample) rfStatus.textContent = `${latestRfSample.source || 'RF source'} · updated just now`;
    else if (latestDeviceRfSample) rfStatus.textContent = `Radio activity · ${latestDeviceRfSample.frequency_mhz} MHz · channel ${latestDeviceRfSample.channel}`;
    else if (interfaceData) rfStatus.textContent = `${interfaceData.ssid || 'Wi-Fi'} · ${interfaceData.signalPercent ?? '--'}% link signal`;
    else rfStatus.textContent = 'No live radio reading';
  };

  source.onerror = () => {
    rfStatus.textContent = 'Backend telemetry unavailable';
  };
}

connectRfTelemetry();
