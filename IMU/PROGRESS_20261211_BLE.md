# BLE acquisition release — 2026-12-11

ESP32-S3 and Render Lab now support Bluetooth LE alongside USB for six ADS channels at nominal 1 kSPS/channel and three IMUs at 100 Hz. Select **Connect → ESP32 · Bluetooth LE**, then the exact BME3201 board. See [operation and protocol](Code/BME3201_IMU_Render_Lab/BLE.md).

The binary protocol retains 24-bit counts, device timestamps, ADC indices, IMU sequence/masks, boot identity, CRC and explicit gaps. Record/replay/export use optional imuLab metadata; old motion-lab-imu/v1 files remain compatible. Reboots, reconnects and explicit USB maintenance invalidate reference and separate acquisition segments.

This commit includes BLE firmware and UI, explicit device selection, transport tests, and the USB maintenance guards needed for coexistence. The published sculpture, palm orientation, calibration settings and src/pose domain remain unchanged.

Validation: 52 tests, TypeScript, Vite production build, isolated Electron startup and Arduino ESP32 3.3.12 compile passed. No hardware was flashed or sampled during publishing. Historical three-IMU and long BLE bench evidence is provided in [compact release evidence](results/BME3201_IMU_Render_Lab/ble_release_20261211.json). These are separate capture/firmware epochs. The 618-second run retained 17 ADC missing samples; USB had additional missing packets. Intermittent IMU loss is not claimed solved.

Firmware: [matching V3 sketch](Code/EMG_IMU_Combined/firmware/EMG_IMU_Combined/EMG_IMU_Combined.ino). Runtime dependencies, compiled products, raw sessions, generated plots and replacement sensor profiles are excluded. No human EMG, battery-only power, range or orientation accuracy certification is implied.
