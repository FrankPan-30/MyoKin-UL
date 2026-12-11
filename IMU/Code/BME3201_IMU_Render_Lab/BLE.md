# Bluetooth LE acquisition

## Connect

Use the updated `EMG_IMU_Combined` V3 firmware and this Render Lab together. ESP32-S3 uses BLE, not a Bluetooth serial COM port. No additional radio module is needed.

1. Power the ESP32. Keep the current bench setup: human electrode leads disconnected from ADS. Firmware starts in **T · Internal test**.
2. Open Render Lab → **Connect → ESP32 · Bluetooth LE → Connect**. Select the exact `BME3201-XXXXXX` board in the device dialog. The installed board's current name is `BME3201-858428`.
3. Wait for **BLE · BME3201-…**. **Signals → EMG** shows the six actual ADS channels. IMU controls, reference, recording, replay and export work as before. A missing sensor stays missing.
4. **Disconnect** ends this connection. Reconnect explicitly and establish a new body reference before another motion trial. An interrupted trial retains its previous segment; do not combine it with the next connection.

USB serial remains available at 921600 baud. Select one source in the app. Bluetooth needs its own power source if USB is removed; BLE does not supply power. This transport change does not validate the electrode protection, bias circuit or computer isolation for human acquisition. Current firmware keeps RLD and lead-off excitation disabled.

The desktop app has an explicit board chooser. Chrome/Edge also support the connection on HTTPS or localhost. A BLE adapter is required. OS pairing through Windows Settings is not the application connection step.

## Timing and completeness

The acquisition rates remain **six EMG channels at nominal 1000 SPS/channel** and **three IMUs at nominal 100 Hz**. Native counts, indices, sensor masks and ESP32 `micros()` timestamps are preserved. BLE delivery delay does not set the measurement time. BLE IMU values retain the original signed register counts with fixed scales (16384 counts/g and 65.5 counts/(°/s)); the adapter formats six decimal places, while legacy USB formats three. Units and sensor ordering are unchanged.

EMG and IMU still share the existing device clock and alignment code. EMG sample times are interpolated between each block's measured first/last DRDY endpoints; they are not individually measured DRDY timestamps. An IMU timestamp is the start of sequential polling, not a simultaneous hardware trigger for all three devices. Preserve explicit `imu_minus_emg_ms`, native rates, clock segments and missing observations. Never associate by notification arrival, host wall time or row index, and never match across reboot/reconnect boundaries.

A boot ID identifies the firmware instance. A changed boot ID or lost GATT connection stops the source and invalidates the body reference. No automatic reconnection or gap filling occurs. Optional metadata is stored at `imuLab.acquisition.transport = {kind:'ble', protocol:'bme3201-ble/v1', bootId}`. Old JSON files without it remain valid; `motion-lab-imu/v1`, `src/pose`, segment names, quaternions and angle definitions are unchanged.

Local MTU is 247; the session requires negotiated **MTU ≥185**. Smaller MTU fails with a visible error and suggests USB. Firmware groups native records for at most 20 ms to reduce notification overhead; it does not average, resample or shift them. A bounded 64-record queue never blocks ADC acquisition. Congestion can discard complete native records or a failed bundle; native indices reveal the resulting gaps. `# BLE_STATS` reports queued records, dropped native records, failed notifications and successful wire messages. These counters are diagnostic, not a guarantee that the host received every notification. Validate sequence continuity in saved data for each environment.

## Wire protocol: bme3201-ble/v1

All integers are little-endian. One client may stream at a time. Characteristics:

| Purpose | UUID |
| --- | --- |
| Service | `b3e32010-7e2b-4fea-9732-5b084195c86f` |
| TX notify | `b3e32011-7e2b-4fea-9732-5b084195c86f` |
| RX write with response | `b3e32012-7e2b-4fea-9732-5b084195c86f` |
| INFO read | `b3e32013-7e2b-4fea-9732-5b084195c86f` |

Each notification starts with a 14-byte header. Its remaining bytes are a contiguous fragment of one body. Notification size is bounded by negotiated MTU−3 and 244 bytes.

| Offset | Field |
| --- | --- |
| 0 | Magic `0xB3` |
| 1 | Version `1` |
| 2 | Type: 1 EMG, 2 IMU, 3 diagnostic, 4 native-record bundle |
| 3 | Flags, currently `0` |
| 4–7 | Boot ID, uint32 |
| 8–9 | Transport message sequence, uint16, wrapping |
| 10–11 | Total body bytes including CRC, uint16, maximum 512 |
| 12–13 | Body fragment offset, uint16 |

Body ends in a little-endian CRC16-CCITT-FALSE (initial `0xFFFF`, polynomial `0x1021`) over the body before the CRC. Reassembly accepts only contiguous fragments of one boot/message/type/length, rejects bad CRC/length/offset and discards partial bodies. It does not turn incomplete packets into measurements. Transport sequence is not a sample index.

| Type | Body before CRC |
| --- | --- |
| 1 | block uint32; first ADC index uint32; first DRDY µs uint32; last DRDY µs uint32; mode ASCII T/N/E; channel mask uint8 (=63); count uint8 (1–10); sample-major CH1…CH6 signed 24-bit counts. Size `19 + 18×count`. |
| 2 | IMU sequence uint32; polling-start µs uint32; valid mask uint8; 18 signed int16 registers (IMU1→3, each ax/ay/az/gx/gy/gz). Size 45. Invalid sensors' zero payload is ignored using the mask, never interpreted as measured zero. |
| 3 | UTF-8 diagnostic beginning `#`. |
| 4 | Repeated `type:uint8, length:uint16, body:length bytes`, types 1/2 only, without inner CRC. Every inner native time/index is unchanged. Outer CRC validates the entire bundle before any record is delivered. |

The client subscribes then writes **S** to request a session. Firmware replies `# BLE_SESSION boot=… mtu=… protocol=1 emg_sps=1000 imu_hz=100 mode=T BENCH_ONLY`. The app waits for this acknowledgement before accepting data. **T / N / E** retain internal-test / shorted-input / external-bench meanings and are executed only by the main acquisition loop. The app waits for `# MODE … READY`; it does not change mode optimistically. External input is not automatically classified as valid physiological EMG. Recording prevents mode changes. No BLE reboot command is exposed.

Validation evidence and current hardware limitations are recorded in `MODIFICATION_PLAN.md` and `../../results/BME3201_IMU_Render_Lab/ble_20261210.json`. Raw captures, Python environments and generated build products remain outside the source deliverable.

## Release scope (2026-12-11)

This repository update contains BLE acquisition and its USB coexistence/maintenance boundary handling. It preserves the previously published sculpture, hand orientation and calibration UI. Palm alignment and later sculpture deformation changes are separate local work. The supplied firmware includes bounded IMU startup recovery and rejects USB I2C maintenance while BLE is connected. This does not establish a root cause or permanent repair for intermittent sensor loss.

The initial and three-IMU retry reports describe separate historical firmware/capture epochs; their hashes are not the current firmware hash. The later 618-second BLE check is summarized in [release evidence](../../results/BME3201_IMU_Render_Lab/ble_release_20261211.json). It retained 17 native ADC missing samples and did not validate human EMG or worn orientation accuracy.
