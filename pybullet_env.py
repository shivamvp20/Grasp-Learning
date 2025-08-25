import pybullet as p
import pybullet_data
import numpy as np
import cv2
import time
import random
import math

class PyBulletGraspEnv:
    def __init__(self, renders=True):
        self._renders = renders
        self.physicsClient = p.connect(p.GUI if self._renders else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81) 
        self.plane_id = p.loadURDF("plane.urdf")

        self.img_width = 128
        self.img_height = 128
        self.camera_target_pos = [0, 0, 0.1]
        self.camera_distance = 0.8 
        self.camera_yaw = 90
        self.camera_pitch = -45
        self.camera_roll = 0
        self.fov = 60
        self.near_val = 0.02 
        self.far_val = 1.0  
        self.view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=self.camera_target_pos,
            distance=self.camera_distance,
            yaw=self.camera_yaw,
            pitch=self.camera_pitch,
            roll=self.camera_roll,
            upAxisIndex=2
        )
        self.projection_matrix = p.computeProjectionMatrixFOV(
            fov=self.fov,
            aspect=float(self.img_width) / self.img_height,
            nearVal=self.near_val,
            farVal=self.far_val
        )

        self.object_id = None
        self.object_urdf_path = "duck_vhacd.urdf"
        self.reset()

    def reset(self):
        if self.object_id is not None:
            p.removeBody(self.object_id)

        start_x = random.uniform(-0.05, 0.05)
        start_y = random.uniform(-0.05, 0.05)
        start_z = 0.05 
        start_orientation = p.getQuaternionFromEuler([0, 0, random.uniform(0, 2 * np.pi)])

        self.object_id = p.loadURDF(self.object_urdf_path, basePosition=[start_x, start_y, start_z], baseOrientation=start_orientation)

        for _ in range(50):
            self.step_simulation()
        return self.get_depth_image()

    def get_depth_image(self):
        width, height, rgbImg, depthImg, segImg = p.getCameraImage(
            self.img_width,
            self.img_height,
            viewMatrix=self.view_matrix,
            projectionMatrix=self.projection_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL if self._renders else p.ER_TINY_RENDERER
        )
        depth_array = np.reshape(depthImg, (height, width))
        depth_meters = self.far_val * self.near_val / (self.far_val - (self.far_val - self.near_val) * depth_array)
        depth_meters = np.clip(depth_meters, self.near_val, self.far_val)
        return depth_meters

    def set_object_orientation(self, orientation_index, num_orientations=16):
        if self.object_id is None:
            return

        try:
            current_pos, _ = p.getBasePositionAndOrientation(self.object_id)
            target_angle = orientation_index * (2 * math.pi / num_orientations)
            new_orn = p.getQuaternionFromEuler([0, 0, target_angle])
            p.resetBasePositionAndOrientation(self.object_id, current_pos, new_orn)
            self.step_simulation(steps=10)
        except Exception as e:
            print(f"Error setting object orientation: {e}")

    def step_simulation(self, steps=1):
        for _ in range(steps):
            p.stepSimulation()
            if self._renders:
                time.sleep(1./120.)

    def close(self):
        if self.physicsClient >= 0:
             p.disconnect(self.physicsClient)
        self.physicsClient = -1

if __name__ == "__main__":
    env = PyBulletGraspEnv()
    try:
        for i in range(5):
            print(f"Reset {i+1}")
            initial_depth = env.reset()
            display_depth = cv2.normalize(initial_depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            cv2.imshow("Depth Image", display_depth)
            cv2.waitKey(500) 
            for orient_idx in range(16):
                 env.set_object_orientation(orient_idx)
                 depth_now = env.get_depth_image()
                 display_depth_now = cv2.normalize(depth_now, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                 cv2.imshow("Depth Image", display_depth_now)
                 print(f"Orientation index: {orient_idx}")
                 key = cv2.waitKey(200) 
                 if key == ord('q'):
                      raise KeyboardInterrupt 

    except KeyboardInterrupt:
        print("Quitting.")
    finally:
        env.close()
        cv2.destroyAllWindows()
