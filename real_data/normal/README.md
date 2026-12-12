# Normal-arm real acquisitions — 2026-12-11

Ten original JSON recordings explicitly supplied by the user for this upload. The user describes these as normal-arm real single ball-grasp trials. This batch is **not simulated compensation** and does not establish a medical diagnosis. Added to the repository on 2026-12-12; 2026-12-11 is the date embedded in the original filenames.

The original filenames, formatting, samples, timestamps, calibration and metadata are preserved byte for byte. In particular, the existing S-REHAB / rehabilitation-example profile label is retained; it is an application profile label, not evidence that the participant has a stroke or is a rehabilitation patient. Use the user-supplied **normal_arm** condition in manifest.json when organising this batch.

## Contents

Each motion-lab-imu/v1 JSON contains pose quaternions and saved reference offsets, plus imuLab.acquisition.emg (six raw 24-bit channels) and imuLab.acquisition.imu (raw acceleration/angular velocity, validity masks and native timestamps). It also retains the recorded phase events. All EMG blocks in this batch report external-input mode E and six-channel mask 63. No aligned CSV is required to recover these source readings.

Channel order: BB, TB, AD, MD, FCR, ECR. Nominal acquisition rates: 1000 SPS/channel EMG and 100 Hz IMU.

| Original filename | Trial ID | Pose span (s) | EMG samples/channel | IMU frames | ADC index gaps | IMU sequence gaps |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MotionLab_S-REHAB_2026-12-11_14_imu.json | ui-7 | 6.250 | 6250 | 626 | 0 | 0 |
| MotionLab_S-REHAB_2026-12-11_16_imu.json | ui-9 | 7.040 | 7040 | 705 | 0 | 0 |
| MotionLab_S-REHAB_2026-12-11_17_imu.json | ui-10 | 7.050 | 7050 | 706 | 0 | 0 |
| MotionLab_S-REHAB_2026-12-11_18_imu.json | ui-11 | 6.700 | 6710 | 671 | 0 | 0 |
| MotionLab_S-REHAB_2026-12-11_22_imu.json | ui-15 | 7.740 | 7750 | 775 | 0 | 0 |
| MotionLab_S-REHAB_2026-12-11_23_imu.json | ui-16 | 6.740 | 6750 | 675 | 0 | 0 |
| MotionLab_S-REHAB_2026-12-11_24_imu.json | ui-17 | 5.870 | 5870 | 588 | 0 | 0 |
| MotionLab_S-REHAB_2026-12-11_25_imu.json | ui-18 | 6.500 | 6500 | 651 | 0 | 0 |
| MotionLab_S-REHAB_2026-12-11_26_imu.json | ui-19 | 6.050 | 6060 | 606 | 0 | 0 |
| MotionLab_S-REHAB_2026-12-11_27_imu.json | ui-20 | 6.300 | 6310 | 631 | 0 | 0 |

## Timing and labels

Use ESP32 device timestamps and the saved acquisition origin to align EMG, IMU, zero-based pose samples and phase events. The acquisition t values and pose/event t values may have different zero points. Expand EMG blocks using their measured first/last DRDY endpoints. These are interpolated per-sample times; IMUs carry sequential polling-start times. Preserve native rates, explicit missing samples and clock segments; never align by host arrival, row position or across reboot/reconnect boundaries. The phase labels are coarse trial labels and do not independently identify precise ball-contact or release instants.

## Integrity and quality

See manifest.json for each original SHA-256 / Git blob hash, counts, native rates and sequence-gap checks. Byte integrity and valid JSON are not physiological quality certification. The previously reviewed _27 trial contains substantial 50-Hz-family interference; retain this batch as raw data and perform signal-quality checks before training. No filtering, resampling, gap filling or source-label rewriting was performed for this upload.

The ten user-labelled simulated-compensation trials are stored separately in ../compensation/ with their own manifest. This normal batch has been relocated to real_data/normal/; original JSON and manifest contents are unchanged. Do not mix condition labels or overwrite these originals.
