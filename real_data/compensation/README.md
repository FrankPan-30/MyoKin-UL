# Compensatory arm movements — real recordings

Ten original JSON trials supplied by the user on 2026-12-12. The user identifies this batch as compensation; the preceding task specifies simulated compensation. **The sensor recordings are real; the compensation is deliberately simulated.** This condition does not establish a medical diagnosis. The 2026-12-11 date is retained from original filenames.

Files remain byte-for-byte unchanged, including original profile metadata, reference/calibration, phase events and device timestamps. No synthetic samples, filtering, resampling or gap filling were introduced. Six-channel EMG is external-input mode E (mask 63). Three-IMU validity masks remain explicit.

| Original filename | Trial ID | Pose span (s) | EMG samples/channel | IMU frames | ADC gaps | IMU gaps |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MotionLab_S002_2026-12-11_03_imu.json | ui-23 | 7.060 | 7060 | 707 | 0 | 0 |
| MotionLab_S002_2026-12-11_04_imu.json | ui-24 | 7.800 | 7790 | 781 | 0 | 0 |
| MotionLab_S002_2026-12-11_05_imu.json | ui-25 | 6.360 | 6370 | 637 | 0 | 0 |
| MotionLab_S002_2026-12-11_06_imu.json | ui-26 | 6.750 | 6750 | 676 | 0 | 0 |
| MotionLab_S002_2026-12-11_07_imu.json | ui-27 | 6.400 | 6410 | 641 | 0 | 0 |
| MotionLab_S002_2026-12-11_08_imu.json | ui-28 | 6.060 | 6070 | 607 | 0 | 0 |
| MotionLab_S002_2026-12-11_09_imu.json | ui-29 | 6.890 | 6900 | 690 | 0 | 0 |
| MotionLab_S002_2026-12-11_10_imu.json | ui-30 | 6.000 | 6010 | 601 | 0 | 0 |
| MotionLab_S002_2026-12-11_11_imu.json | ui-31 | 5.980 | 5990 | 599 | 0 | 0 |
| MotionLab_S002_2026-12-11_12_imu.json | ui-32 | 6.400 | 6410 | 641 | 0 | 0 |

The companion manifest records raw-file SHA-256/Git hashes, counts, masks and native-rate checks. Keep separate trial/clock boundaries. Use the ESP32 device clock and saved origin to align EMG, raw IMU and zero-based pose/events; do not use host arrival or row position. EMG times use DRDY endpoint interpolation; IMU times use sequential polling-start. Coarse phase markers do not independently locate ball contact/release. Structural completeness is not physiological or orientation quality certification.

Normal-arm trials are in [../normal](../normal/).
