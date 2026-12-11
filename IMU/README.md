> Latest BLE release: [2026-12-11](PROGRESS_20261211_BLE.md). [Connect and protocol](Code/BME3201_IMU_Render_Lab/BLE.md).

# IMU / ADS1298 project

Latest progress: [2026-12-09](PROGRESS_20261209.md). Previous milestones: [2026-12-05](PROGRESS_20261205.md), [2026-12-02](PROGRESS_20261202.md).

- Current six-channel EMG / three-IMU interface (sculpture pose, reference-relative forearm rotation and offline Annotate workspace): [Code/BME3201_IMU_Render_Lab](Code/BME3201_IMU_Render_Lab). Follow its README to install, build and launch `Start_Render_Lab.cmd`.
- Current ESP32-S3 firmware: [Code/EMG_IMU_Combined/firmware/EMG_IMU_Combined](Code/EMG_IMU_Combined/firmware/EMG_IMU_Combined). V2 sends six ADS channels at nominal 1 kSPS/channel and three IMUs at 100 Hz.
- Completed accelerometer calibration and fit records: [results/EMG_IMU_Combined](results/EMG_IMU_Combined). The original six-face calibration is retained.
- Compact bench and compatibility evidence: [results/BME3201_IMU_Render_Lab](results/BME3201_IMU_Render_Lab).

The earlier MATLAB dashboards and IMU examples are retained as historical versions. The MATLAB CH1 dashboard does not parse the V2 six-channel stream; use IMU Render Lab for the current firmware. Open only one application on the serial port at a time.

Current validation is bench only. Internal-test waveforms, shorted-input noise and floating desk-electrode voltages are not physiological EMG. Human input protection, bias electrode circuitry and electrical isolation remain unvalidated; RLD and lead-off excitation remain disabled. Raw captures, trial recordings, plots, dependency folders and build outputs are excluded from this progress update.
