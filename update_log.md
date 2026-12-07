# GazeFollower Update Log


## Version 1.1.1 - 2026-12-07

- Remove `MultivariateRidgeCalibration` and restore `SVRCalibration` as the default calibration algorithm
- Fix `SVRCalibration` OpenCV SVM model loading and add SVR synchronization for multiprocessing mode
- Remove `BlazeFaceAlignment` and `blaze_face.mnn`, standardizing on `MediaPipeFaceAlignment` for default face and eye patch extraction
- Add comprehensive GitHub Wiki documentation

## Version 1.0.2 (Build 1) - 2025-01-05

- Add blaze face alignment
- Fix mediapipe version
- Update `MGazeNetGazeEstimator.py` using MNN module

## Version 1.0.1 (Build 1) - 2025-07-21

- Add compatibility for Python versions 3.7 through 3.13
- Update `requirements.txt` to remove version-specific dependencies