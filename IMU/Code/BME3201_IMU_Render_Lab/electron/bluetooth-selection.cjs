// One explicit device choice per Web Bluetooth request. Never pick the first radio.
function createBluetoothSelection(show, { initialDelay = 600, timeout = 30000 } = {}) {
  let request;
  function finish(current, id) {
    if (request !== current) return;
    request = undefined; clearTimeout(current.timer); clearTimeout(current.deadline);
    current.abort.abort(); current.callback(id);
  }
  async function display(current) {
    if (request !== current || current.showing) return;
    // Windows often reports an address before the scan-response device name.
    // Keep scanning briefly instead of showing an empty modal immediately.
    if (!current.devices.length && Date.now() < current.waitUntil) {
      current.timer = setTimeout(() => display(current), 250); return;
    }
    current.showing = true;
    const devices = current.devices.slice();
    try {
      const result = await show({
        type: 'question', title: 'Select BME3201 Bluetooth LE device',
        message: devices.length ? 'Choose your ESP32' : 'No BME3201 device found yet',
        detail: 'Only matching BME3201 BLE devices are listed. Confirm the name printed by your ESP32.',
        buttons: [...devices.map(d => d.deviceName + ' · ' + d.deviceId), 'Scan again', 'Cancel'],
        defaultId: devices.length, cancelId: devices.length + 1, noLink: true, signal: current.abort.signal,
      });
      if (request !== current) return;
      if (result.response < devices.length) finish(current, devices[result.response].deviceId);
      else if (result.response === devices.length) {
        current.showing = false; current.waitUntil = Date.now() + 5000;
        current.timer = setTimeout(() => display(current), 2000);
      } else finish(current, '');
    } catch { finish(current, ''); }
  }
  return {
    update(devices, callback) {
      if (!request) {
        request = { callback, devices: [], showing: false, waitUntil: Date.now() + 5000, abort: new AbortController() };
        const current = request;
        current.timer = setTimeout(() => display(current), initialDelay);
        current.deadline = setTimeout(() => finish(current, ''), timeout);
      }
      request.devices = devices.filter(d => typeof d.deviceId === 'string' && /^BME3201-[0-9A-F]{6}$/i.test(d.deviceName || ''));
    },
    cancel() { if (request) finish(request, ''); },
  };
}
module.exports = { createBluetoothSelection };
