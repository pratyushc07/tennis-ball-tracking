# Tennis Project: Automated "In/Out" Line Calling & Bounce Detection

An automated pipeline for tennis analysis using deep learning, physics-based trajectory analysis, and machine learning. This project takes a single broadcast-quality camera feed and performs ball tracking, court detection, bounce detection, and automated line calling.

![](pics/hard.gif)
![](pics/grass.gif)
![](pics/clay.gif)

## Key Features (Novel Contributions)
This specific implementation builds upon standard tracknet models by adding robust, physics-aware inference components:

* **Kalman Filter Smoothing:** Utilizes a constant-velocity Kalman filter to interpolate missing ball detections (due to motion blur), reject outliers, and compute frame-wise smooth velocities.
* **Physics-based Bounce Detection:** Introduces a training-free mathematical algorithm that detects bounces by evaluating Vertical Velocity sign reversals and sudden acceleration spikes.
* **Confidence-Scored In/Out Line Calling:** Maps the bounce pixel coordinates to a 2D court reference via Homography, then calculates the signed Euclidean distance to the nearest line to deliver a Hawk-Eye style In/Out classification (`CLEAR`, `CLOSE`, or `MARGINAL`).
* **Speed Estimation:** Trajectory velocities at bounce frames are converted from pixel space to real-world metric space (km/h) utilizing the standard physical dimensions of a tennis court.

## Baseline Deep Learning Models
* **Ball Detection (TrackNet):** A modified U-Net processing 3 consecutive frames.
* **Court Detection:** A U-Net that predicts heatmaps for 14 standard tennis court keypoints.
* **Baseline Bounce Detection:** A CatBoost Regressor trained on extracted trajectory features. 

## How to Run

1. **Prerequisites:** Ensure you have Python installed.
2. **Setup:** Install required packages.
   ```bash
   pip install -r requirements.txt
   ```
3. **Execute:** Run the main pipeline on your target video. You can choose the bounce detection method (`physics`, `catboost`, or `both` to fuse predictions).
   ```bash
   python main.py --path_ball_track_model model_best.pt --path_court_model model_tennis_court_det.pt --path_bounce_model ctb_regr_bounce.cbm --path_input_video <input.mp4> --path_output_video <output.avi> --method both
   ```

*Ensure your input video is preferably 1280x720 and 30fps.*
