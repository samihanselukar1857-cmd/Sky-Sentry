import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 4174);
const execFileAsync = promisify(execFile);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
};

let latestRfSample = null;

async function runPowerShell(script) {
  const { stdout } = await execFileAsync('powershell.exe', [
    '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-Command', script,
  ], { windowsHide: true, maxBuffer: 1024 * 1024 });
  return stdout.trim();
}

async function discoverDevices() {
  const output = await runPowerShell(`
    Get-PnpDevice -PresentOnly |
      Where-Object { $_.FriendlyName -match 'Wi-Fi|Wireless|802\\.11|RTL|TL-WN|TP-Link|Radio' } |
      Select-Object FriendlyName,Status,Class,InstanceId |
      ConvertTo-Json -Compress
  `);

  let devices = [];
  if (output) {
    const parsed = JSON.parse(output);
    devices = Array.isArray(parsed) ? parsed : [parsed];
  }
  return devices.map(device => ({
    name: device.FriendlyName,
    status: device.Status,
    class: device.Class,
    id: device.InstanceId,
  }));
}

async function readWifiInterfaces() {
  try {
    const { stdout } = await execFileAsync('netsh.exe', ['wlan', 'show', 'interfaces'], {
      windowsHide: true,
      maxBuffer: 1024 * 1024,
    });
    return parseWlanInterfaces(stdout);
  } catch (error) {
    return [{ name: 'Wi-Fi', available: false, error: error.message }];
  }
}

function buildDeviceRfSample(interfaces) {
  const iface = interfaces.find(item => item.available && item.state?.toLowerCase() === 'connected');
  if (!iface || iface.frequency_mhz == null) return null;
  return {
    timestamp: new Date().toISOString(),
    source: iface.description || iface.name || 'Windows Wi-Fi adapter',
    ssid: iface.ssid,
    bssid: iface.bssid,
    frequency_mhz: iface.frequency_mhz,
    channel: iface.channel,
    band: iface.band,
    rssi_dbm: iface.rssiDbm,
    signalPercent: iface.signalPercent,
  };
}

function channelTo2_4GHzMhz(channel) {
  if (channel >= 1 && channel <= 13) return 2412 + (channel - 1) * 5;
  if (channel === 14) return 2484;
  return null;
}

function channelTo5GHzMhz(channel) {
  if (channel >= 36 && channel <= 64) return 5000 + channel * 5;
  if (channel >= 100 && channel <= 144) return 5000 + channel * 5;
  if (channel >= 149 && channel <= 177) return 5000 + channel * 5;
  return null;
}

function parseWlanInterfaces(output) {
  const blocks = output.split(/\r?\n\r?\n/).filter(block => block.trim());
  if (!blocks.length) return [];

  return blocks.map(block => {
    const value = name => {
      const match = block.match(new RegExp(`^\\s*${name}\\s*:\\s*(.*)$`, 'mi'));
      return match ? match[1].trim() : null;
    };
    const rssi = value('Signal')?.match(/(-?\d+)/)?.[1];
    const channel = value('Channel');
    const channelNumber = channel ? Number(channel) : null;
    const band = value('Band') || '';
    const frequencyMhz = channelNumber
      ? (band.includes('5') ? channelTo5GHzMhz(channelNumber) : channelTo2_4GHzMhz(channelNumber))
      : null;
    return {
      name: value('Name'),
      description: value('Description'),
      state: value('State'),
      ssid: value('SSID'),
      bssid: value('BSSID'),
      band: value('Band'),
      channel: channelNumber,
      frequency_mhz: frequencyMhz,
      signalPercent: rssi ? Number(rssi) : null,
      rssiDbm: value('Rssi') ? Number(value('Rssi').match(/-?\d+/)?.[0]) : null,
      available: true,
    };
  });
}

const server = http.createServer((req, res) => {
  const url = new URL(req.url, 'http://127.0.0.1');

  if (url.pathname === '/api/rf/sample' && req.method === 'POST') {
    let body = '';
    req.on('data', chunk => {
      body += chunk;
      if (body.length > 16 * 1024) req.destroy();
    });
    req.on('end', () => {
      try {
        const sample = JSON.parse(body);
        const frequencyMhz = Number(sample.frequency_mhz);
        const rssiDbm = Number(sample.rssi_dbm);
        const rfProbability = Number(sample.rf_probability ?? sample.rf_match_probability);
        if (!Number.isFinite(frequencyMhz) || frequencyMhz <= 0 || !Number.isFinite(rssiDbm)) {
          throw new Error('frequency_mhz and rssi_dbm must be numeric');
        }
        if (!Number.isFinite(rfProbability) || rfProbability < 0 || rfProbability > 1) {
          throw new Error('rf_probability must be numeric and between 0 and 1');
        }
        latestRfSample = {
          timestamp: new Date().toISOString(),
          frequency_mhz: frequencyMhz,
          rssi_dbm: rssiDbm,
          rf_probability: rfProbability,
          channel: Number.isFinite(Number(sample.channel)) ? Number(sample.channel) : null,
          source: String(sample.source || 'RF sensor'),
        };
        res.writeHead(202, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
        res.end(JSON.stringify({ accepted: true, sample: latestRfSample }));
      } catch (error) {
        res.writeHead(400, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ accepted: false, error: error.message }));
      }
    });
    return;
  }

  if (url.pathname === '/api/devices') {
    discoverDevices().then(devices => {
      res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
      res.end(JSON.stringify({ devices, tlwn722nDetected: devices.some(d => /TL-WN722N|TP-Link/i.test(d.name || '')) }));
    }).catch(error => {
      res.writeHead(500, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: error.message }));
    });
    return;
  }

  if (url.pathname === '/api/rf/status') {
    Promise.all([discoverDevices(), readWifiInterfaces()]).then(([devices, interfaces]) => {
      const tlwn = devices.find(d => /TL-WN722N|TP-Link/i.test(d.name || ''));
      res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
      res.end(JSON.stringify({
        timestamp: new Date().toISOString(),
        adapterDetected: Boolean(tlwn),
        adapter: tlwn || null,
        interfaces,
        spectrumCapture: false,
        packetCapture: false,
        rfSample: latestRfSample,
        deviceRfSample: buildDeviceRfSample(interfaces),
        mode: tlwn ? 'adapter detected; packet/spectrum mode not initialized' : 'TL-WN722N not detected',
      }));
    }).catch(error => {
      res.writeHead(500, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: error.message }));
    });
    return;
  }

  if (url.pathname === '/api/rf/events') {
    res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-store', 'Connection': 'keep-alive' });
    const send = async () => {
      try {
        const [devices, interfaces] = await Promise.all([discoverDevices(), readWifiInterfaces()]);
        const tlwn = devices.find(d => /TL-WN722N|TP-Link/i.test(d.name || ''));
        res.write(`data: ${JSON.stringify({ timestamp: new Date().toISOString(), adapterDetected: Boolean(tlwn), adapter: tlwn || null, interfaces, rfSample: latestRfSample, deviceRfSample: buildDeviceRfSample(interfaces) })}\n\n`);
      } catch (error) {
        res.write(`data: ${JSON.stringify({ error: error.message })}\n\n`);
      }
    };
    send();
    const timer = setInterval(send, 3000);
    req.on('close', () => clearInterval(timer));
    return;
  }

  const requested = url.pathname === '/' ? '/index.html' : url.pathname;
  const relative = decodeURIComponent(requested).replace(/^\/+/, '');
  const file = path.resolve(ROOT, relative);

  if (file !== ROOT && !file.startsWith(ROOT + path.sep)) {
    res.writeHead(403).end('Forbidden');
    return;
  }

  fs.stat(file, (statError, stat) => {
    if (statError || !stat.isFile()) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('Not found');
      return;
    }

    res.writeHead(200, {
      'Content-Type': MIME[path.extname(file)] || 'application/octet-stream',
      'Cache-Control': 'no-store',
    });
    fs.createReadStream(file).pipe(res);
  });
});

server.listen(PORT, '127.0.0.1', () => {
  console.log(`SkySentry live monitor: http://127.0.0.1:${PORT}`);
});
