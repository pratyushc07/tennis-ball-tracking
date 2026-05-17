import numpy as np


class KalmanTracker:
    """
    Kalman Filter for tennis ball trajectory smoothing, gap interpolation,
    and velocity estimation.
    
    State vector: [x, y, vx, vy]
    Measurement vector: [x, y]
    
    Uses constant-velocity motion model with process noise to handle
    acceleration (gravity, spin, etc.)
    """

    def __init__(self, dt=1.0, process_noise=50.0, measurement_noise=10.0):
        """
        :param dt: time step between frames (1.0 for frame-based)
        :param process_noise: process noise magnitude (higher = more responsive to changes)
        :param measurement_noise: measurement noise (higher = smoother but slower to respond)
        """
        self.dt = dt

        # State transition matrix (constant velocity model)
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1,  0],
            [0, 0, 0,  1]
        ], dtype=np.float64)

        # Measurement matrix (we observe x, y)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float64)

        # Process noise covariance
        self.Q = np.eye(4, dtype=np.float64) * process_noise
        self.Q[0, 0] = process_noise * 0.5   # x position
        self.Q[1, 1] = process_noise * 0.5   # y position
        self.Q[2, 2] = process_noise * 2.0   # vx (velocity changes more)
        self.Q[3, 3] = process_noise * 2.0   # vy

        # Measurement noise covariance
        self.R = np.eye(2, dtype=np.float64) * measurement_noise

        # Initial state and covariance
        self.x = np.zeros(4, dtype=np.float64)  # [x, y, vx, vy]
        self.P = np.eye(4, dtype=np.float64) * 1000.0  # High initial uncertainty

        self.initialized = False

    def predict(self):
        """Predict next state."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x.copy()

    def update(self, measurement):
        """Update state with measurement [x, y]."""
        z = np.array(measurement, dtype=np.float64)
        y = z - self.H @ self.x  # Innovation
        S = self.H @ self.P @ self.H.T + self.R  # Innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)  # Kalman gain
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x.copy()

    def mahalanobis_distance(self, measurement):
        """
        Compute Mahalanobis distance of measurement from predicted state.
        Used for outlier rejection.
        """
        z = np.array(measurement, dtype=np.float64)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        d = np.sqrt(y.T @ np.linalg.inv(S) @ y)
        return d

    def smooth_and_interpolate(self, ball_track, max_gap=5, outlier_threshold=5.0):
        """
        Process raw ball detections through the Kalman filter.
        
        :param ball_track: list of (x, y) tuples, (None, None) for missing detections
        :param max_gap: maximum consecutive missing frames to interpolate
        :param outlier_threshold: Mahalanobis distance threshold for outlier rejection
        :return: dict with:
            'smoothed_track': list of (x, y) smoothed positions
            'velocities': list of (vx, vy) velocity estimates
            'is_interpolated': list of bools (True if position was interpolated)
            'is_outlier': list of bools (True if original detection was rejected)
        """
        n = len(ball_track)
        smoothed_track = [(None, None)] * n
        velocities = [(0.0, 0.0)] * n
        is_interpolated = [False] * n
        is_outlier = [False] * n

        gap_count = 0

        for i in range(n):
            x_meas, y_meas = ball_track[i]
            has_measurement = x_meas is not None and y_meas is not None

            if not self.initialized:
                if has_measurement:
                    self.x = np.array([x_meas, y_meas, 0, 0], dtype=np.float64)
                    self.P = np.eye(4, dtype=np.float64) * 100.0
                    self.initialized = True
                    smoothed_track[i] = (x_meas, y_meas)
                    velocities[i] = (0.0, 0.0)
                    gap_count = 0
                continue

            # Predict step
            predicted = self.predict()

            if has_measurement:
                # Check for outliers
                dist = self.mahalanobis_distance([x_meas, y_meas])

                if dist > outlier_threshold:
                    # Outlier — use prediction instead
                    is_outlier[i] = True
                    smoothed_track[i] = (predicted[0], predicted[1])
                    velocities[i] = (predicted[2], predicted[3])
                    gap_count += 1
                else:
                    # Valid measurement — update
                    state = self.update([x_meas, y_meas])
                    smoothed_track[i] = (state[0], state[1])
                    velocities[i] = (state[2], state[3])
                    gap_count = 0
            else:
                # No measurement — use prediction (interpolation)
                gap_count += 1
                if gap_count <= max_gap:
                    smoothed_track[i] = (predicted[0], predicted[1])
                    velocities[i] = (predicted[2], predicted[3])
                    is_interpolated[i] = True
                else:
                    # Gap too long — reset filter
                    smoothed_track[i] = (None, None)
                    velocities[i] = (0.0, 0.0)
                    self.initialized = False
                    self.P = np.eye(4, dtype=np.float64) * 1000.0

        return {
            'smoothed_track': smoothed_track,
            'velocities': velocities,
            'is_interpolated': is_interpolated,
            'is_outlier': is_outlier
        }
