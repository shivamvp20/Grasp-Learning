import torch
import numpy as np
from SRC.env.pybullet_env import PyBulletGraspEnv
from SRC.models.q1 import Q1Network
from SRC.models.q2 import Q2Network
import pybullet as p
import cv2
import time
import random
import math
import torch.nn.functional as F

NUM_STEPS = 100     
NUM_ORIENTATIONS = 16
PATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RENDER_ENV = True

def main():
    env = PyBulletGraspEnv(renders=RENDER_ENV)
    time.sleep(1)

    q1 = Q1Network(in_channels=1, hidden_dim=32).to(DEVICE)
    q2 = Q2Network(in_channels=1, hidden_dim=32, patch_size=PATCH_SIZE, num_orientations=NUM_ORIENTATIONS).to(DEVICE)
    q1.eval()
    q2.eval()

    try:
        depth_image = env.reset()

        for step in range(NUM_STEPS):
            print(f"\nStep {step + 1}/{NUM_STEPS}")

            depth_image_clipped = np.clip(depth_image, env.near_val, env.far_val)
            depth_norm = (depth_image_clipped - env.near_val) / (env.far_val - env.near_val)
            state_tensor = torch.tensor(depth_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)

            # Predict Pixel and Orientation 
            with torch.no_grad():
                q_map = q1(state_tensor)
                q_map_np = q_map.squeeze().cpu().numpy()
                best_pixel = np.unravel_index(np.argmax(q_map_np), q_map_np.shape)
                print(f"Predicted Pixel (Q1): {best_pixel} (Value: {q_map_np[best_pixel]:.3f})")

                H_img, W_img = state_tensor.shape[2:]
                row, col = best_pixel
                p_h = PATCH_SIZE // 2
                row_start = max(0, row - p_h)
                row_end = min(H_img, row + p_h)
                col_start = max(0, col - p_h)
                col_end = min(W_img, col + p_h)
                patch_extracted = state_tensor[:, :, row_start:row_end, col_start:col_end]

                if patch_extracted.shape[2] > 0 and patch_extracted.shape[3] > 0:
                     patch_tensor = F.interpolate(patch_extracted, size=(PATCH_SIZE, PATCH_SIZE), mode='bilinear', align_corners=False)
                else:
                     patch_tensor = torch.zeros((1, 1, PATCH_SIZE, PATCH_SIZE), device=DEVICE)

                q_orient = q2(patch_tensor)
                orientation_index = torch.argmax(q_orient).item()
                print(f"Predicted Orientation (Q2): {orientation_index} (Value: {q_orient[0, orientation_index]:.3f})")

            env.set_object_orientation(orientation_index, NUM_ORIENTATIONS)

            if RENDER_ENV:
                display_img = (depth_norm * 255).astype(np.uint8)
                display_img_color = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)
                draw_col = max(0, min(best_pixel[1], env.img_width - 1))
                draw_row = max(0, min(best_pixel[0], env.img_height - 1))
                cv2.circle(display_img_color, (draw_col, draw_row), 5, (0, 255, 0), 1)
                angle_rad_viz = orientation_index * (2 * math.pi / NUM_ORIENTATIONS)
                line_len = 15
                end_x = int(draw_col + line_len * math.cos(angle_rad_viz))
                end_y = int(draw_row - line_len * math.sin(angle_rad_viz))
                cv2.line(display_img_color, (draw_col, draw_row), (end_x, end_y), (0, 0, 255), 1)

                cv2.imshow("Depth Image Prediction", display_img_color)
                key = cv2.waitKey(100) 
                if key == ord('q'):
                    break
            time.sleep(0.2)
            depth_image = env.get_depth_image()


    except KeyboardInterrupt:
        print("Quitting.")
    finally:
        env.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
