import numpy as np
import cv2
from court_reference import CourtReference


class SpeedEstimator:
    """
    Estimate ball speed at bounce points using trajectory velocity
    and court-to-real-world scale conversion.
    
    Uses known tennis court dimensions:
    - Singles court: 23.77m x 8.23m
    - Doubles court: 23.77m x 10.97m
    """

    # Real-world court dimensions in meters
    COURT_LENGTH = 23.77  # baseline to baseline
    COURT_WIDTH_SINGLES = 8.23
    COURT_WIDTH_DOUBLES = 10.97

    def __init__(self):
        self.court_ref = CourtReference()
        # Court reference pixel dimensions
        self.ref_height = (self.court_ref.baseline_bottom[0][1] - 
                          self.court_ref.baseline_top[0][1])  # pixels
        self.ref_width = (self.court_ref.right_court_line[0][0] - 
                         self.court_ref.left_court_line[0][0])  # pixels

        # Scale factors: meters per pixel in court reference space
        self.scale_y = self.COURT_LENGTH / self.ref_height
        self.scale_x = self.COURT_WIDTH_DOUBLES / self.ref_width

    def estimate_speed(self, velocities, frame_num, inv_mat, fps=30):
        """
        Estimate ball speed in km/h at a given frame.
        
        :param velocities: list of (vx, vy) pixel velocities per frame
        :param frame_num: frame to estimate speed at
        :param inv_mat: inverse homography matrix (image → court reference)
        :param fps: video frames per second
        :return: speed in km/h, or None if cannot compute
        """
        if frame_num >= len(velocities) or inv_mat is None:
            return None

        vx_px, vy_px = velocities[frame_num]
        if vx_px == 0 and vy_px == 0:
            return None

        # Transform velocity vector to court-reference space
        # We do this by transforming two points and computing the difference
        # Point at current position and point at position + velocity
        try:
            # Use a reference point (center of court) to avoid edge distortion
            ref_point = np.array([640, 360], dtype=np.float32)
            p1 = ref_point.reshape(1, 1, 2)
            p2 = (ref_point + np.array([vx_px, vy_px], dtype=np.float32)).reshape(1, 1, 2)

            p1_court = cv2.perspectiveTransform(p1, inv_mat)[0, 0]
            p2_court = cv2.perspectiveTransform(p2, inv_mat)[0, 0]

            # Velocity in court-reference pixels per frame
            dvx = p2_court[0] - p1_court[0]
            dvy = p2_court[1] - p1_court[1]

            # Convert to meters per frame
            dvx_m = dvx * self.scale_x
            dvy_m = dvy * self.scale_y

            # Speed in meters per second
            speed_mps = np.sqrt(dvx_m**2 + dvy_m**2) * fps

            # Convert to km/h
            speed_kmh = speed_mps * 3.6

            # Sanity check: tennis speeds are typically 50-250 km/h
            if speed_kmh > 300 or speed_kmh < 5:
                return None

            return round(float(speed_kmh), 1)

        except Exception:
            return None
