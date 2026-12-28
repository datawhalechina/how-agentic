"""Local RoboTwin food-serving adaptation with measured physics feedback.

See scene_builder.py for asset/source provenance and compatibility limits.
The policy input mirrors the source's command-state representation; grading
uses physical object poses, velocities and measured gripper openings instead.
"""
import math
from pathlib import Path
import numpy as np
import sapien
from scene_builder import build_scene


class FoodServingScene:
    def __init__(self, assets, seed=0, raytracing=True):
        self.seed = seed
        self.scene,self.robot,head,self.objects,self.details,self._apply = build_scene(
            Path(assets),seed=seed,raytracing=raytracing,denoiser='none')
        self.cameras = {'cam_high':head}
        self.camera_links = {}
        links = {link.name:link for link in self.robot.get_links()}
        for camera,link in [('cam_left_wrist','left_camera'),('cam_right_wrist','right_camera')]:
            if link not in links:
                raise RuntimeError(f'Missing robot camera mount: {link}')
            self.cameras[camera] = self.scene.add_camera(camera,640,480,math.radians(37),.1,100)
            self.camera_links[camera] = links[link]
        self.command_state = np.array([0]*6+[1]+[0]*6+[1],dtype=np.float32)
        self.joints = self.robot.get_active_joints()
        self.indices = {j.name:i for i,j in enumerate(self.joints)}
        self.arm_names = [f'{arm}_joint{i}' for arm in ('fl','fr') for i in range(1,7)]
        self.arm_columns = [0,1,2,3,4,5,7,8,9,10,11,12]
        self.steps = 0
        self.completion_seconds = 0.0
        self.required_completion_seconds = 1.0

    def physics_tick(self):
        self.robot.set_qf(self.robot.compute_passive_force(gravity=True,coriolis_and_centrifugal=True))
        self.scene.step()
        # Count physical time, not policy requests or sampled endpoint frames.
        if self.grade()['physical_completion']:
            self.completion_seconds += self.scene.get_timestep()
        else:
            self.completion_seconds = 0.0

    def observe(self):
        for name,link in self.camera_links.items(): self.cameras[name].entity.set_pose(link.get_pose())
        self.scene.update_render()
        images = {}
        for name,cam in self.cameras.items():
            cam.take_picture()
            images[name] = (cam.get_picture('Color')[:,:,:3].clip(0,1)*255).astype(np.uint8)
        return self.command_state.copy(), images

    def step(self, action, substeps=15):
        raw = np.asarray(action,dtype=np.float32)
        if raw.shape != (14,) or not np.isfinite(raw).all():
            raise ValueError('Expected 14 finite action values')
        applied = raw.copy()
        for name,col in zip(self.arm_names,self.arm_columns):
            lo,hi = self.joints[self.indices[name]].get_limits()[0]
            applied[col] = np.clip(applied[col],lo,hi)
        applied[[6,13]] = np.clip(applied[[6,13]],0,1)
        self._apply(applied)
        self.command_state = applied
        for _ in range(substeps):
            self.physics_tick()
        self.steps += 1
        return {'step':self.steps,'raw_action':raw.tolist(),'applied_action':applied.tolist(),
                'clipped_channels':int(np.count_nonzero(raw!=applied)),**self.grade()}

    def point(self,name,index):
        info = self.details[name]['model_data']
        transform = np.array(info['functional_matrix'][index])
        transform[:3,3] *= info['scale']
        return (self.objects[name].pose.to_transformation_matrix()@transform)[:3,3]

    def grade(self):
        foods = ('006_hamburg','005_french-fries')
        xy,z,speeds,angular = [],[],[],[]
        for i,name in enumerate(foods):
            difference = self.point(name,0)-self.point('008_tray',i)
            xy.append(float(np.linalg.norm(difference[:2])))
            z.append(float(abs(difference[2])))
            body = self.objects[name].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
            speeds.append(float(np.linalg.norm(body.linear_velocity)))
            angular.append(float(np.linalg.norm(body.angular_velocity)))
        qpos = self.robot.get_qpos()
        openings = [float(qpos[self.indices[n]]) for n in ['fl_joint7','fr_joint7']]
        planar = all(v<.08 for v in xy)
        height = all(v<.05 for v in z)
        # A thick object can hold the fingers apart even under a close command.
        # Opening width alone is therefore not evidence that the grasp ended.
        finger_names = {'fl_link7','fl_link8','fr_link7','fr_link8'}
        finger_contacts = set()
        for contact in self.scene.get_contacts():
            names = {body.entity.name for body in contact.bodies}
            if names.intersection(foods) and names.intersection(finger_names):
                finger_contacts.add(tuple(sorted(names)))
        commanded_open = bool(np.all(self.command_state[[6,13]]>.8))
        released = all(v>.035 for v in openings) and commanded_open and not finger_contacts
        settled = all(v<.03 for v in speeds) and all(v<.3 for v in angular)
        dropped = any(self.objects[n].pose.p[2]<.65 for n in foods)
        return {'planar_errors_m':xy,'height_errors_m':z,'linear_speed_m_s':speeds,
                'angular_speed_rad_s':angular,'gripper_opening_m':openings,
                'food_positions_m':{n:self.objects[n].pose.p.tolist() for n in foods},
                'command_gripper':self.command_state[[6,13]].tolist(),
                'finger_food_contacts':[list(pair) for pair in sorted(finger_contacts)],
                'released':bool(released),
                'upstream_style_planar_check':planar and bool(np.all(self.command_state[[6,13]]>.8)),
                'physical_completion':planar and height and released and settled,
                'completion_seconds':self.completion_seconds,
                'completion_confirmed':bool(planar and height and released and settled
                    and self.completion_seconds+1e-8>=self.required_completion_seconds),
                'dropped':dropped}

    def settle(self, ticks=250):
        for _ in range(ticks):
            self.physics_tick()
        return self.grade()

    def settle_and_check(self):
        """Return the final physical grade and the two-stage policy verdict."""
        before = self.grade()
        # Preserve the full hold for diagnostics and replay. It cannot supply
        # missing confirmation time after the last allowed action.
        final = self.settle()
        final['confirmed_before_settle'] = before['completion_confirmed']
        passed = (before['completion_confirmed'] and final['completion_confirmed']
                  and not before['dropped'] and not final['dropped'])
        return final, passed

    def add_observer(self, width=960, height=540):
        """Display camera only. Never included in the learned policy's inputs."""
        self.observer = self.scene.add_camera('shop_observer',width,height,math.radians(50),.1,100)
        position = np.array([.9,-1.4,1.6])
        forward = np.array([0,-.19,.75])-position
        forward /= np.linalg.norm(forward)
        left = np.cross([0,0,1],forward)
        left /= np.linalg.norm(left)
        matrix = np.eye(4)
        matrix[:3,:3] = np.stack([forward,left,np.cross(forward,left)],axis=1)
        matrix[:3,3] = position
        self.observer.entity.set_pose(sapien.Pose(matrix))

    def observer_frame(self):
        self.scene.update_render()
        self.observer.take_picture()
        return (self.observer.get_picture('Color')[:,:,:3].clip(0,1)*255).astype(np.uint8)
