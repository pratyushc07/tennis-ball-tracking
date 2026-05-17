import numpy as np


class PhysicsBounceDetector:
    """
    Physics-based bounce detection using Y-velocity sign reversal
    and acceleration spike analysis.
    
    Detects bounces on BOTH halves of the court:
    - Bottom half (near camera): ball goes DOWN (vy>0) then bounces UP (vy<0)
    - Top half (far from camera): ball goes UP (vy<0) then bounces DOWN (vy>0)
    
    A bounce is confirmed when:
    1. Y-velocity sign reversal occurs (either direction)
    2. Y-acceleration magnitude exceeds threshold (sudden change)
    3. Ball is within valid frame region (not at extreme edges)
    """

    def __init__(self, accel_threshold=2.0, min_bounce_gap=10, 
                 min_y_ratio=0.15, max_y_ratio=0.85, velocity_window=2):
        """
        :param accel_threshold: minimum |acceleration| to confirm a bounce
        :param min_bounce_gap: minimum frames between consecutive bounces
        :param min_y_ratio: minimum y-position ratio (filters out detections at very top)
        :param max_y_ratio: maximum y-position ratio (filters out detections at very bottom)
        :param velocity_window: number of frames to average velocity over
        """
        self.accel_threshold = accel_threshold
        self.min_bounce_gap = min_bounce_gap
        self.min_y_ratio = min_y_ratio
        self.max_y_ratio = max_y_ratio
        self.velocity_window = velocity_window

    def predict(self, ball_track, velocities=None, frame_height=720):
        """
        Detect bounces from ball trajectory using physics analysis.
        
        :param ball_track: list of (x, y) positions
        :param velocities: list of (vx, vy) from Kalman filter (optional)
        :param frame_height: video frame height
        :return: set of frame numbers where bounces occurred
        """
        n = len(ball_track)

        # Compute velocities if not provided
        if velocities is None:
            vy = self._compute_velocities(ball_track)
        else:
            vy = [v[1] for v in velocities]

        # Compute acceleration
        ay = self._compute_acceleration(vy)

        # Detect bounce candidates: ANY vy sign change (both court halves)
        candidates = []

        for i in range(2, n - 1):
            x, y = ball_track[i]
            if x is None or y is None:
                continue

            # y-position filter (must be within valid court region)
            y_ratio = y / frame_height
            if y_ratio < self.min_y_ratio or y_ratio > self.max_y_ratio:
                continue

            # Get velocity values around this frame
            vy_before = self._avg_velocity(vy, i - self.velocity_window, i)
            vy_after = self._avg_velocity(vy, i, i + self.velocity_window)

            if vy_before is None or vy_after is None:
                continue

            # Skip if velocities are too small (noise)
            if abs(vy_before) < 0.5 and abs(vy_after) < 0.5:
                continue

            is_bounce = False

            # Case 1: Bottom-half bounce — ball going DOWN then UP
            # In image coords: vy > 0 (down), then vy < 0 (up)
            if vy_before > 0.5 and vy_after < -0.5:
                is_bounce = True

            # Case 2: Top-half bounce — ball going UP then DOWN
            # In image coords: vy < 0 (up/away), then vy > 0 (down/back)
            if vy_before < -0.5 and vy_after > 0.5:
                is_bounce = True

            if is_bounce:
                # Confirm with acceleration spike
                accel = abs(ay[i]) if ay[i] is not None else 0
                # Also check acceleration in neighboring frames (bounce might span 2-3 frames)
                accel_neighbors = [abs(ay[j]) for j in range(max(0, i-1), min(n, i+2)) 
                                   if ay[j] is not None]
                max_accel = max(accel_neighbors) if accel_neighbors else accel

                if max_accel >= self.accel_threshold:
                    candidates.append((i, max_accel, y_ratio))
                    
        # Filter: keep only strongest bounce in each cluster
        bounces = self._filter_candidates(candidates)

        print(f"  Physics detector: {len(vy)} velocity samples, "
              f"{len(candidates)} candidates, {len(bounces)} final bounces")
        for frame, accel, yr in candidates:
            side = "BOTTOM" if yr > 0.5 else "TOP"
            print(f"    Candidate frame {frame}: accel={accel:.1f}, y_ratio={yr:.2f} ({side} half)")

        return bounces

    def _compute_velocities(self, ball_track):
        """Compute Y-velocity from raw positions."""
        n = len(ball_track)
        vy = [None] * n
        for i in range(1, n):
            if ball_track[i][1] is not None and ball_track[i - 1][1] is not None:
                vy[i] = ball_track[i][1] - ball_track[i - 1][1]
        return vy

    def _compute_acceleration(self, vy):
        """Compute Y-acceleration from velocities."""
        n = len(vy)
        ay = [None] * n
        for i in range(1, n):
            if vy[i] is not None and vy[i - 1] is not None:
                ay[i] = vy[i] - vy[i - 1]
        return ay

    def _avg_velocity(self, vy, start, end):
        """Average velocity over a window, ignoring None values."""
        start = max(0, start)
        end = min(len(vy), end)
        vals = [v for v in vy[start:end] if v is not None]
        if len(vals) == 0:
            return None
        return sum(vals) / len(vals)

    def _filter_candidates(self, candidates):
        """Keep strongest bounce per cluster (within min_bounce_gap frames)."""
        if not candidates:
            return set()

        candidates.sort(key=lambda x: x[0])
        filtered = []
        current_best = candidates[0]

        for i in range(1, len(candidates)):
            frame, accel, yr = candidates[i]
            if frame - current_best[0] < self.min_bounce_gap:
                if accel > current_best[1]:
                    current_best = candidates[i]
            else:
                filtered.append(current_best[0])
                current_best = candidates[i]
        filtered.append(current_best[0])

        return set(filtered)
