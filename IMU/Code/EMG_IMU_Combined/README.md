> 2026-12-10: V3 firmware adds BLE alongside USB: six ADS channels at 1 kSPS/channel and three IMUs at 100 Hz. Use `../BME3201_IMU_Render_Lab/Start_Render_Lab.cmd` and see [BLE operation and protocol](../BME3201_IMU_Render_Lab/BLE.md). Build with Arduino ESP32 core 3.3.12, target `esp32:esp32:esp32s3`; the core's built-in BLE library is sufficient. RLD and lead-off excitation remain disabled; bench only. The MATLAB CH1 dashboard below is historical and has not been adapted to the six-channel/BLE stream.

# ADS1298 + three-IMU acquisition prototype

### IMU read diagnostics (2026-12-10)

The USB-only `D` command queues a read-only probe on the existing I2C acquisition task, including sensors that were not configured at boot. `# IMU_PROBE` reports native `start_us`, bus/address, a real address ACK probe (`ack_code`), WHO_AM_I and power/rate/range register readbacks. It does not change the sensor configuration or restart the device clock. `configured=0` means initialization did not succeed; use the independent probe to determine present availability.

`# IMU_ERRORS` separates transmission failure, short read, buffer failure, all-zero burst and repeated suspect gyro bytes. These counters count read attempts, while `read_failures` counts frames still missing after the existing retry. On Arduino ESP32 3.3.12, an address probe code 2 means NACK and 5 means timeout; `endTransmission(false)` alone only stages the repeated-start transaction and is not evidence of a physical ACK. See the installed core's Wire implementation and the [MPU-60x0 register map](https://www.mouser.com/datasheet/2/306/RM-MPU-60xxA_rev_4-736751.pdf).

Diagnostics and I2C timeouts may overrun a 10 ms polling slot. The sequence advances across missed polling slots instead of emitting a catch-up burst. Raw polling-start timestamps, ADC DRDY endpoints, native indices and validity masks remain explicit. Perform probes outside a calibration/recording window. Sensor absence is not replaced with zero measurements, and diagnostic data is not physiological EMG.

### Explicit IMU bench recovery (2026-12-11)

Startup initialization now makes up to three attempts per sensor and verifies power, rate, filter and range register readbacks before reporting READY. This addresses transient startup misses; it does not prove that an intermittent electrical fault has been repaired. Failure/retry counters remain cumulative and are not cleared to hide a previous outage.

If a sensor still fails, startup makes at most two additional controller-rebuild passes before publishing acquisition frames. Each pass reinitializes both buses and verifies all modules; `# IMU_INIT_RECOVERY` records the previous configured flags and native time. This is a bounded startup fallback, not an automatic reset during recording. If all passes fail, the module stays invalid and the UI labels its missing state **INIT FAILED**. A 0/0 frame-failure counter in that state means polling was skipped, not that the sensor was successfully read.

Bus 0 now boots at 50 kHz for the shared two-module connection; bus 1 remains at 100 kHz. The IMU polling target remains 100 Hz, with actual rates and gaps checked from native timestamps. A lower bus bitrate is a conservative operating choice, not proof of the original fault's cause.

USB-only maintenance commands: `C` recreates both I2C controllers at their current rates, `L` selects bus 0 at 50 kHz, and `F` selects bus 0 at 100 kHz for comparison. Bus 1 stays at 100 kHz. All operations stay on the I2C task; pins and addresses remain unchanged. Each command reinitializes all three IMUs, so stop recording and disconnect BLE first. Commands are rejected while BLE is connected or ADS is in external mode E. There is no automatic periodic reset. Bench data remains ADS internal test T or shorted input N.

`# IMU_MAINTENANCE BEGIN/END` includes the epoch, native `start_us`, bus rates and resulting configured flags. No IMU frame is output during maintenance, old queued frames are discarded, and the next sequence explicitly advances across missed polling slots. ESP32 micros and ADC DRDY counters continue; sensor reinitialization is an explicit acquisition boundary, not a fictitious device reboot. The updated Render Lab cancels calibration, clears the body reference and interrupts an existing recording on BEGIN; END starts a new acquisition segment before new IMU data. Do not align data across this boundary or join it into a previous trial. Native raw timestamps remain unchanged. Other serial consumers must implement the same boundary handling before using maintenance commands during a connection.

Current code snapshot: 2026-12-02. English MATLAB dashboard with **Live signals**, **Desk test** and **Body test** pages. The original single/three-IMU project elsewhere under IMU/Code remains as historical work.

## Run

Requires MATLAB R2025b and Signal Processing Toolbox. Windows launchers assume MATLAB at C:/Program Files/MATLAB/R2025b; edit this installation path if needed. Default serial port is COM3 at 921600 baud. Close other serial viewers before connecting.

- Start with [matlab/Start_Fixture_Test.cmd](matlab/Start_Fixture_Test.cmd) for the desk test. ADS stays in internal-test mode.
- [matlab/Start_Body_Test.cmd](matlab/Start_Body_Test.cmd) opens the wearable IMU page. Confirm the actual mounting before reference capture; this launcher also keeps ADS in internal-test mode.
- [matlab/Start_EMG_IMU.cmd](matlab/Start_EMG_IMU.cmd) opens Live signals and requests external CH1 bench input. This does not authorize human electrode use.
- Every launcher contains the same three pages. Save results before switching between Desk and Body; switching invalidates the reference and starts a separate test interval. Viewing Live signals leaves the current test context intact.

The current firmware sketch is [firmware/EMG_IMU_Combined/EMG_IMU_Combined.ino](firmware/EMG_IMU_Combined/EMG_IMU_Combined.ino), with IMUConcurrent.h in the same sketch directory. ESP32-S3 / Arduino ESP32 core 3.3.12. Current V3 rates: ADS CH1–6 nominal 1 kSPS per channel, IMUs 100 Hz. IMUs use +/-2 g and +/-500 deg/s. The historical MATLAB dashboard below predates six-channel/BLE support.

## Repository data layout

Source: IMU/Code/EMG_IMU_Combined. Completed sensor parameters: IMU/results/EMG_IMU_Combined/sensor_calibration.json. emg_imu_results_dir.m resolves this repository layout and the original local module/results layout. Saved test folders are created under the same results directory.

The included calibration belongs to the three physical modules, in their original order. Do not reuse it for replacement hardware or another unit. All three gyro and six-face fits are complete; no old body reference is restored. A new mounting confirmation and reference are required after wearing, repositioning, mode changes, restart, stream loss or expiry.

This update intentionally includes source, instructions, necessary calibration and a compact completion record. Large raw sessions, images, temporary diagnostics, generated test output and MATLAB logs are excluded.

## Operation

Use [THREE_PAGE_TEST_GUIDE.txt](THREE_PAGE_TEST_GUIDE.txt) for the current detailed Chinese procedure. The short desk procedure is: fix boards 1/2; place all boards flat with +Z/LED up and +X aligned; Set reference; slowly move board 3 +X from horizontal to vertical and back. Initial elbow is about 0 deg, arm elevation about 90 deg, lateral plane about 0 deg. Use a rigid measured angle to validate accuracy. Reference capture itself does not establish accuracy. The engineering reference expires after 60 s.

In Body test, Mounting confirms IMU 1 sternum, IMU 2 upper arm, IMU 3 forearm, the side and signed axes. Default +Z/-X/-X is only the previous mounting candidate. The reference pose is upright trunk with the tested arm supported straight forward horizontally. The program waits for new steady data for up to 15 s, permits bounded breathing motion and reports failed gates. Body estimates are engineering outputs with independent wearable accuracy still pending.

## Wiring

| Module | ESP32-S3 connection |
|---|---|
| IMU 1 | SDA GPIO1, SCL GPIO2, AD0 GND; address 0x68 |
| IMU 2 | SDA GPIO1, SCL GPIO2, AD0 3V3; address 0x69 |
| IMU 3 | SDA GPIO4, SCL GPIO5, AD0 GND; address 0x68 |
| All IMUs | 3V3 and common GND |
| ADS1298 SPI | SCLK12, DIN11, DOUT13, CS10, DRDY9, START8, RESET7 |

Keep the camera ribbon disconnected for this pin allocation. Input protection, bias/reference electrode circuitry and PC isolation have not been validated for human EMG; electrodes remain disconnected from a person. RLD and lead-off excitation are off. Firmware boots in T internal test; N input short measures electronics noise; E reads external CH1 for bench work. R reboots the existing firmware.

## Verification and current limitations

Run from MATLAB: add this matlab directory to the path, then run_tests. Results go to a temporary directory by default. Checks cover known synthetic motion, EMG processing and invalid-signal rejection, separate fixture/body angle columns, reference expiry/cancellation and three-page UI construction. They do not establish human angular or physiological accuracy.

The Dec 2 hand-held desk test produced clear motion response; its physical 90 deg target was approximate and was not an independent accuracy validation. At the end, IMU 2 gyro saturation correctly cleared the reference. Later IMU 1 was absent from a boot, then recovered following a software restart without agent wiring changes. All three modules returned correct IDs and 480 post-reboot frames were valid; no particular faulty wire was identified. That historical firmware initialized each IMU once. The Dec 11 revision adds bounded startup retries and explicit bench recovery as described above; it does not silently reset a live acquisition.

Only acceleration and gyro attitude fusion is implemented; heading drift remains. No validated wrist angle, force, torque or hand trajectory is supplied. EMG timing, UI cues and clock mapping still require validation. The full six-channel human EMG system is not yet implemented or validated.
