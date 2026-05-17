import cv2
from court_detection_net import CourtDetectorNet
import numpy as np
from court_reference import CourtReference
from bounce_detector import BounceDetector
from physics_bounce_detector import PhysicsBounceDetector
from kalman_tracker import KalmanTracker
from person_detector import PersonDetector
from ball_detector import BallDetector
from in_out_detector import InOutDetector
from speed_estimator import SpeedEstimator
from utils import scene_detect
import argparse
import torch

def read_video(path_video, target_width=1280, target_height=720):
    cap = cv2.VideoCapture(path_video)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if ret:
            # Resize to expected resolution to save memory
            if frame.shape[1] != target_width or frame.shape[0] != target_height:
                frame = cv2.resize(frame, (target_width, target_height))
            frames.append(frame)
        else:
            break    
    cap.release()
    return frames, fps

def get_court_img():
    court_reference = CourtReference()
    court = court_reference.build_court_reference()
    court = cv2.dilate(court, np.ones((10, 10), dtype=np.uint8))
    court_img = (np.stack((court, court, court), axis=2)*255).astype(np.uint8)
    return court_img

def get_bounce_color(classification, confidence):
    """Get color based on classification and confidence level."""
    if classification == 'IN':
        if confidence == 'CLEAR':
            return (0, 200, 0)      # Deep green
        elif confidence == 'CLOSE':
            return (0, 255, 128)    # Light green
        else:  # MARGINAL
            return (0, 255, 255)    # Yellow-green
    else:  # OUT
        if confidence == 'CLEAR':
            return (0, 0, 200)      # Deep red
        elif confidence == 'CLOSE':
            return (0, 100, 255)    # Orange-red
        else:  # MARGINAL
            return (0, 200, 255)    # Yellow-orange


def main(frames, scenes, bounces, ball_track, homography_matrices, kps_court, persons_top, persons_bottom,
         in_out_results=None, draw_trace=False, trace=7, label_duration=30,
         kalman_data=None, speed_data=None):
    """
    :params
        frames: list of original images
        scenes: list of beginning and ending of video fragment
        bounces: list of image numbers where ball touches the ground
        ball_track: list of (x,y) ball coordinates
        homography_matrices: list of homography matrices
        kps_court: list of 14 key points of tennis court
        persons_top: list of person bboxes located in the top of tennis court
        persons_bottom: list of person bboxes located in the bottom of tennis court
        in_out_results: dict {frame_num: {'classification', 'distance', 'confidence'}}
        draw_trace: whether to draw ball trace
        trace: the length of ball trace
        label_duration: number of frames to display IN/OUT label after a bounce
        kalman_data: dict with 'smoothed_track', 'is_interpolated', 'is_outlier' from Kalman filter
        speed_data: dict {frame_num: speed_kmh}
    :return
        imgs_res: list of resulting images
    """
    imgs_res = []
    width_minimap = 166
    height_minimap = 350
    if in_out_results is None:
        in_out_results = {}
    if speed_data is None:
        speed_data = {}
    # Track active label: [text, color, ball_x, ball_y, frames_remaining] or None
    active_label = None
    is_track = [x is not None for x in homography_matrices] 
    for num_scene in range(len(scenes)):
        sum_track = sum(is_track[scenes[num_scene][0]:scenes[num_scene][1]])
        len_track = scenes[num_scene][1] - scenes[num_scene][0]

        eps = 1e-15
        scene_rate = sum_track/(len_track+eps)
        if (scene_rate > 0.5):
            court_img = get_court_img()

            for i in range(scenes[num_scene][0], scenes[num_scene][1]):
                img_res = frames[i]
                inv_mat = homography_matrices[i]

                # draw ball trajectory
                if ball_track[i][0]:
                    if draw_trace:
                        for j in range(0, trace):
                            if i-j >= 0:
                                if ball_track[i-j][0]:
                                    draw_x = int(ball_track[i-j][0])
                                    draw_y = int(ball_track[i-j][1])
                                    img_res = cv2.circle(frames[i], (draw_x, draw_y),
                                    radius=3, color=(0, 255, 0), thickness=2)
                    else:    
                        img_res = cv2.circle(img_res , (int(ball_track[i][0]), int(ball_track[i][1])), radius=5,
                                             color=(0, 255, 0), thickness=2)
                        img_res = cv2.putText(img_res, 'ball', 
                              org=(int(ball_track[i][0]) + 8, int(ball_track[i][1]) + 8),
                              fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                              fontScale=0.8,
                              thickness=2,
                              color=(0, 255, 0))

                # Draw Kalman interpolated points (cyan circles)
                if kalman_data and i < len(kalman_data['is_interpolated']):
                    if kalman_data['is_interpolated'][i]:
                        sx, sy = kalman_data['smoothed_track'][i]
                        if sx is not None:
                            img_res = cv2.circle(img_res, (int(sx), int(sy)),
                                               radius=4, color=(255, 255, 0), thickness=2)

                # draw court keypoints
                if kps_court[i] is not None:
                    for j in range(len(kps_court[i])):
                        img_res = cv2.circle(img_res, (int(kps_court[i][j][0, 0]), int(kps_court[i][j][0, 1])),
                                          radius=0, color=(0, 0, 255), thickness=10)

                height, width, _ = img_res.shape

                # draw bounce in minimap with IN/OUT color coding (only for filtered results)
                if i in in_out_results and inv_mat is not None:
                    result = in_out_results[i]
                    classification = result['classification']
                    confidence = result.get('confidence', 'CLEAR')
                    distance = result.get('distance', 0)
                    bounce_color = get_bounce_color(classification, confidence)

                    ball_point = ball_track[i]
                    ball_point = np.array(ball_point, dtype=np.float32).reshape(1, 1, 2)
                    ball_point = cv2.perspectiveTransform(ball_point, inv_mat)
                    court_img = cv2.circle(court_img, (int(ball_point[0, 0, 0]), int(ball_point[0, 0, 1])),
                                                       radius=0, color=bounce_color, thickness=50)

                    # Build label text with confidence and speed
                    bx = int(ball_track[i][0]) if ball_track[i][0] else 0
                    by = int(ball_track[i][1]) if ball_track[i][1] else 0
                    label_text = f"{classification}"
                    if distance != 0:
                        label_text += f" ({abs(distance):.0f}px)"
                    
                    # Add speed if available
                    speed_text = ""
                    if i in speed_data and speed_data[i] is not None:
                        speed_text = f"{round(speed_data[i], 1)} km/h"

                    active_label = [label_text, bounce_color, bx, by, label_duration, speed_text]

                minimap = court_img.copy()

                # draw persons
                persons = persons_top[i] + persons_bottom[i]                    
                for j, person in enumerate(persons):
                    if len(person[0]) > 0:
                        person_bbox = list(person[0])
                        img_res = cv2.rectangle(img_res, (int(person_bbox[0]), int(person_bbox[1])),
                                                (int(person_bbox[2]), int(person_bbox[3])), [255, 0, 0], 2)

                        # transmit person point to minimap
                        person_point = list(person[1])
                        person_point = np.array(person_point, dtype=np.float32).reshape(1, 1, 2)
                        person_point = cv2.perspectiveTransform(person_point, inv_mat)
                        minimap = cv2.circle(minimap, (int(person_point[0, 0, 0]), int(person_point[0, 0, 1])),
                                                           radius=0, color=(255, 0, 0), thickness=80)

                minimap = cv2.resize(minimap, (width_minimap, height_minimap))
                img_res[30:(30 + height_minimap), (width - 30 - width_minimap):(width - 30), :] = minimap

                # Draw active IN/OUT label on the main video
                if active_label is not None:
                    text, color, lx, ly, remaining = active_label[0], active_label[1], active_label[2], active_label[3], active_label[4]
                    speed_text = active_label[5] if len(active_label) > 5 else ""
                    if remaining > 0:
                        # Draw IN/OUT label with background
                        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
                        cv2.rectangle(img_res, (lx + 10, ly - th - 15), (lx + 10 + tw + 10, ly - 5),
                                      (0, 0, 0), -1)
                        cv2.putText(img_res, text,
                                    org=(lx + 15, ly - 12),
                                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                                    fontScale=1.2,
                                    thickness=3,
                                    color=color)
                        # Draw speed below the IN/OUT label
                        if speed_text:
                            (sw, sh), _ = cv2.getTextSize(speed_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                            cv2.rectangle(img_res, (lx + 10, ly + 2), (lx + 10 + sw + 10, ly + sh + 12),
                                          (0, 0, 0), -1)
                            cv2.putText(img_res, speed_text,
                                        org=(lx + 15, ly + sh + 8),
                                        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                                        fontScale=0.7,
                                        thickness=2,
                                        color=(255, 255, 255))
                        active_label[4] = remaining - 1
                    else:
                        active_label = None

                imgs_res.append(img_res)

        else:    
            imgs_res = imgs_res + frames[scenes[num_scene][0]:scenes[num_scene][1]] 
    return imgs_res        
 
def write(imgs_res, fps, path_output_video):
    height, width = imgs_res[0].shape[:2]
    out = cv2.VideoWriter(path_output_video, cv2.VideoWriter_fourcc(*'DIVX'), fps, (width, height))
    for num in range(len(imgs_res)):
        frame = imgs_res[num]
        out.write(frame)
    out.release()    


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--path_ball_track_model', type=str, help='path to pretrained model for ball detection')
    parser.add_argument('--path_court_model', type=str, help='path to pretrained model for court detection')
    parser.add_argument('--path_bounce_model', type=str, help='path to pretrained model for bounce detection')
    parser.add_argument('--path_input_video', type=str, help='path to input video')
    parser.add_argument('--path_output_video', type=str, help='path to output video')
    parser.add_argument('--method', type=str, default='physics', choices=['physics', 'catboost', 'both'],
                        help='bounce detection method: physics (novel), catboost (baseline), or both')
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')
    frames, fps = read_video(args.path_input_video) 
    print(f'Video: {len(frames)} frames at {fps} fps')
    scenes = scene_detect(args.path_input_video)    

    print('=== STEP 1: Ball Detection (TrackNet) ===')
    ball_detector = BallDetector(args.path_ball_track_model, device)
    ball_track = ball_detector.infer_model(frames)

    print('=== STEP 2: Kalman Filter Smoothing (NOVEL) ===')
    kalman = KalmanTracker(dt=1.0, process_noise=50.0, measurement_noise=10.0)
    kalman_data = kalman.smooth_and_interpolate(ball_track, max_gap=5, outlier_threshold=5.0)
    
    # Use Kalman-smoothed track for downstream processing
    smoothed_track = kalman_data['smoothed_track']
    velocities = kalman_data['velocities']
    
    n_interpolated = sum(kalman_data['is_interpolated'])
    n_outliers = sum(kalman_data['is_outlier'])
    print(f'  Kalman: {n_interpolated} frames interpolated, {n_outliers} outliers rejected')

    print('=== STEP 3: Court Detection (Neural Network) ===')
    court_detector = CourtDetectorNet(args.path_court_model, device)
    homography_matrices, kps_court = court_detector.infer_model(frames)

    print('=== STEP 4: Person Detection ===')
    person_detector = PersonDetector(device)
    persons_top, persons_bottom = person_detector.track_players(frames, homography_matrices, filter_players=False)

    print('=== STEP 5: Bounce Detection ===')
    if args.method in ['physics', 'both']:
        print('--- Physics-based bounce detection (NOVEL) ---')
        physics_detector = PhysicsBounceDetector(
            accel_threshold=2.0, min_bounce_gap=10, min_y_ratio=0.30
        )
        bounces_physics = physics_detector.predict(smoothed_track, velocities, frame_height=720)
        print(f'  Physics bounces: {sorted(bounces_physics)}')

    if args.method in ['catboost', 'both']:
        print('--- CatBoost bounce detection (baseline) ---')
        bounce_detector = BounceDetector(args.path_bounce_model)
        x_ball = [x[0] for x in smoothed_track]
        y_ball = [x[1] for x in smoothed_track]
        bounces_catboost = bounce_detector.predict(x_ball, y_ball)
        print(f'  CatBoost bounces: {sorted(bounces_catboost)}')

    # Select bounce method
    if args.method == 'physics':
        bounces = bounces_physics
    elif args.method == 'catboost':
        bounces = bounces_catboost
    else:  # both — merge
        bounces = bounces_physics | bounces_catboost
        print(f'  Merged bounces: {sorted(bounces)}')

    print('=== STEP 6: IN/OUT Classification with Confidence (NOVEL) ===')
    in_out_detector = InOutDetector(court_type='singles')
    in_out_results = in_out_detector.detect(bounces, smoothed_track, homography_matrices)

    print('=== STEP 7: Speed Estimation (NOVEL) ===')
    speed_estimator = SpeedEstimator()
    speed_data = {}
    for frame_num in in_out_results:
        inv_mat = homography_matrices[frame_num] if frame_num < len(homography_matrices) else None
        speed = speed_estimator.estimate_speed(velocities, frame_num, inv_mat, fps=fps)
        speed_data[frame_num] = speed
        if speed:
            print(f'  Frame {frame_num}: {round(speed, 1)} km/h')

    print('=== STEP 8: Rendering Output Video ===')
    imgs_res = main(frames, scenes, bounces, smoothed_track, homography_matrices, kps_court, 
                    persons_top, persons_bottom,
                    in_out_results=in_out_results, draw_trace=True,
                    kalman_data=kalman_data, speed_data=speed_data)

    write(imgs_res, fps, args.path_output_video)
    print(f'=== DONE: Output saved to {args.path_output_video} ===')
