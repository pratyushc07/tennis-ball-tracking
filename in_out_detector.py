import numpy as np
import cv2
from court_reference import CourtReference


class InOutDetector:
    def __init__(self, court_type='singles'):
        """
        :param court_type: 'singles' or 'doubles' - which court lines to use for IN/OUT
        """
        self.court_ref = CourtReference()
        self.court_type = court_type

    def detect(self, bounces, ball_track, homography_matrices, min_bounce_gap=10,
               min_y_ratio=0.30, frame_height=720):
        """
        Classify each bounce as IN or OUT with confidence scoring.
        
        :param bounces: set of frame indices where ball bounces
        :param ball_track: list of (x, y) ball coordinates per frame
        :param homography_matrices: list of inverse homography matrices per frame
        :param min_bounce_gap: minimum frame gap between consecutive bounces
        :param min_y_ratio: minimum y-position ratio in frame for valid bounce
        :param frame_height: height of the video frame
        :return: dict {frame_num: {
            'classification': 'IN'/'OUT',
            'court_pos': (x, y),
            'distance': float (signed distance to nearest line, + = in, - = out),
            'confidence': str ('CLEAR'/'CLOSE'/'MARGINAL')
        }}
        """
        print(f"  Raw bounces ({len(bounces)}): {sorted(bounces)}")

        # Sort bounces and filter duplicates
        sorted_bounces = sorted(bounces)
        filtered_bounces = []
        for b in sorted_bounces:
            if len(filtered_bounces) == 0 or (b - filtered_bounces[-1]) >= min_bounce_gap:
                filtered_bounces.append(b)
        print(f"  After gap filter ({len(filtered_bounces)}): {filtered_bounces}")

        results = {}
        for frame_num in filtered_bounces:
            if frame_num >= len(ball_track) or frame_num >= len(homography_matrices):
                continue

            ball_point = ball_track[frame_num]
            inv_mat = homography_matrices[frame_num]

            if ball_point[0] is None or inv_mat is None:
                continue

            # Filter: ball too high in frame
            ball_y_ratio = ball_point[1] / frame_height
            if ball_y_ratio < min_y_ratio:
                continue

            # Transform to court-reference coordinates
            ball_pos = np.array(ball_point, dtype=np.float32).reshape(1, 1, 2)
            court_pos = cv2.perspectiveTransform(ball_pos, inv_mat)
            court_x = court_pos[0, 0, 0]
            court_y = court_pos[0, 0, 1]

            if not self._is_reasonable_court_position(court_x, court_y):
                continue

            # Get signed distance to court boundary (NOVELTY: confidence scoring)
            distance, is_in = self._get_distance_to_boundary(court_x, court_y)
            classification = 'IN' if is_in else 'OUT'

            # Determine confidence level based on distance
            abs_dist = abs(distance)
            if abs_dist > 50:
                confidence = 'CLEAR'
            elif abs_dist > 20:
                confidence = 'CLOSE'
            else:
                confidence = 'MARGINAL'

            print(f"  Frame {frame_num}: {classification} ({confidence}) "
                  f"dist={distance:.1f}px at court pos ({court_x:.1f}, {court_y:.1f})")

            results[frame_num] = {
                'classification': classification,
                'court_pos': (court_x, court_y),
                'distance': distance,
                'confidence': confidence
            }

        return results

    def _get_distance_to_boundary(self, x, y):
        """
        Compute signed distance from point to court boundary.
        Positive = inside, Negative = outside.
        Uses cv2.pointPolygonTest with measureDist=True.
        """
        if self.court_type == 'singles':
            polygon = np.array([
                self.court_ref.left_inner_line[0],
                self.court_ref.right_inner_line[0],
                self.court_ref.right_inner_line[1],
                self.court_ref.left_inner_line[1],
            ], dtype=np.float32)
        else:
            polygon = np.array([
                self.court_ref.baseline_top[0],
                self.court_ref.baseline_top[1],
                self.court_ref.baseline_bottom[1],
                self.court_ref.baseline_bottom[0],
            ], dtype=np.float32)

        point = (float(x), float(y))
        # measureDist=True returns signed distance: positive=inside, negative=outside
        distance = cv2.pointPolygonTest(polygon, point, measureDist=True)
        is_in = distance >= 0
        return distance, is_in

    def _is_reasonable_court_position(self, x, y, margin=500):
        """Check if position is within reasonable court area."""
        court = self.court_ref
        x_min = court.left_court_line[0][0] - margin
        x_max = court.right_court_line[0][0] + margin
        y_min = court.baseline_top[0][1] - margin
        y_max = court.baseline_bottom[0][1] + margin
        return x_min <= x <= x_max and y_min <= y <= y_max
