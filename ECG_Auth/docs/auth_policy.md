# ECG Authentication Policy

## Subject assignment

Manual uploads and watch uploads are assigned to the currently selected subject in
the web UI. File names and JSON metadata are treated as source metadata only.

This prevents a file renamed as another subject from being accepted as that
subject's ECG.

## Template registration gate

Registration creates the reference template, so the signal quality gate is
stricter than ordinary verification.

Current values are stored in `models/plain_cnn1d_config.json` under
`quality_policy.registration`.

- Minimum samples: `14000`
- Minimum duration: `28.0 s`
- Minimum completeness: `0.933`
- Maximum missing samples: `1000`
- Maximum lead-off count: `20`
- Maximum invalid samples: `100`

## Verification gate

Verification allows slightly lower collection completeness because it represents
ordinary repeated measurements, but it still rejects signals with insufficient
length, low completeness, flat tail, or near-zero variance.

Current values are stored in `models/plain_cnn1d_config.json` under
`quality_policy.verification`.

## Similarity threshold

The default threshold is `0.85`. This is a project parameter, not an external
medical or biometric standard.

To calibrate it from local data, run:

```bat
cd /d ECG_Auth
python scripts\calibrate_threshold.py --write-config
```

The script compares same-subject pairs and different-subject pairs from
`data/extracted/raw/*_model_waveform.json`, then writes:

- `outputs/threshold_calibration.json`
- an updated `threshold` and `threshold_source` in `models/plain_cnn1d_config.json`

Use the resulting FAR/FRR summary as the explanation for the selected threshold.
