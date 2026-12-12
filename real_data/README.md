# Real EMG and IMU data

User-supplied real acquisitions, organised by the performed movement condition. The repository-root dataset is separate from IMU software and bench evidence.

| Folder | Condition | Original JSON trials |
| --- | --- | ---: |
| [normal](normal/) | Normal-arm ball-grasp trials, as reported by the user | 10 |
| [compensation](compensation/) | Deliberately simulated compensatory arm movements, as reported by the user | 10 |

Both conditions contain real ESP32 USB recordings of six external-input EMG channels and three IMUs, with original raw payloads, timestamps, pose quaternions, reference/calibration and phase events preserved. Each folder includes README and manifest. Original filenames/profile IDs are retained; condition labels come from the user and are not clinical diagnoses. In particular the normal batch retains an S-REHAB example profile name.

Keep original device clocks, native rates, missing samples and reboot/reconnect boundaries. Per-sample EMG timing is interpolated from DRDY endpoints; IMU frame timing is sequential polling-start. Use saved acquisition origins for zero-based pose/event alignment. No host-time matching, resampling or gap filling was performed for this upload. Raw-data integrity does not certify signal quality or anatomical accuracy.

The previous real_acquisitions/normal_arm/2026-12-11 location has been replaced by real_data/normal. The original ten normal JSON files and original normal manifest remain unchanged. Added/organised on 2026-12-12; filenames retain their original date.
