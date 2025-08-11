import blenderproc as bproc
import numpy as np
import os
import random
import json
import argparse
import debugpy
from colorsys import hsv_to_rgb
import bpy
import h5py
from PIL import Image
import matplotlib.cm as cm
import cv2
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
import shutil
import glob

NUM_IMAGES = 10

# Set the path for 3D models and HDRI files
resources_dir = "/datashare/project/"

# Directory for surgical tools models
models_dir = os.path.join(resources_dir, "surgical_tools_models/")
needle_holder_model_dir = os.path.join(models_dir, "needle_holder/")
tweezers_model_dir = os.path.join(models_dir, "tweezers/")

# Directories for background images
hdri_dir = os.path.join(resources_dir, "haven/hdris/")

# Directory for the current file
current_file_dir = os.path.dirname(os.path.abspath(__file__))

def create_path(path, dir_name):
    path = os.path.join(path, dir_name)
    os.makedirs(path, exist_ok=True)
    return path
# Output directory for generated data
output_dir = create_path(current_file_dir, "output/")

# Loading the 3D models of surgical instruments
def load_all_instruments():
    extract_objs = lambda dir: [os.path.join(dir, f) for f in os.listdir(dir) if f.endswith('.obj')]
    load_objs = lambda path: [bproc.loader.load_obj(obj)[0] for obj in extract_objs(path)]
    return load_objs(needle_holder_model_dir), load_objs(tweezers_model_dir)

def load_instruments():
    # Randomly choose an .obj file from the given directory
    def choose_obj_file(dir):
        return random.choice([os.path.join(dir, f) for f in os.listdir(dir) if f.endswith('.obj')])
    
    # Load the .obj file using the bproc.loader.load_obj method
    def load_obj(path):
        return bproc.loader.load_obj(path)[0]
    
    # Randomly choose the number of instruments to load
    instrument_num = np.random.choice(range(1, 3), p=[0.2, 0.8])
    tool_paths = [choose_obj_file(needle_holder_model_dir), choose_obj_file(tweezers_model_dir)]

    tool_objs = []
    for i in range(instrument_num):
        if len(tool_paths):  # Randomly choose a tool, options are needle holder and tweezers
            tool_path = random.choice(tool_paths)
            tool_paths.remove(tool_path)

        else:  # If we have put two instruments, one needle holder and one tweezers, then we can randomely add more of them.
            dir = random.choice([needle_holder_model_dir, tweezers_model_dir])
            tool_path = choose_obj_file(dir)
        
        tool_obj = load_obj(tool_path)
        # Set the category ID for the object
        c = 2 if "tweezers" in tool_path else 1
        tool_obj.set_cp("category_id", c)
        tool_objs.append(tool_obj)
    return tool_objs


def set_instruments_appearance_and_location(obj): 
    # Iterate through the materials of the object
    for mat in obj.get_materials():
        # Check if the material has a Principled BSDF node (For error-checking purposes).
        has_principled_bsdf = False
        for node in mat.nodes:
            if node.type == 'BSDF_PRINCIPLED':
                has_principled_bsdf = True
                break  # We found the Principled BSDF node, no need to check further
        if not has_principled_bsdf:
            print(f"Material {mat.get_name()} does not have a Principled BSDF node")
            continue

        # If the material is gold, set a random gold color
        if mat.get_name().lower() == "gold":
            try:
                random_gold_hsv_color = np.random.uniform([0.03, 0.95, 48], [0.25, 1.0, 48])
                random_gold_color = list(hsv_to_rgb(*random_gold_hsv_color)) + [1.0]  # add alpha
                mat.set_principled_shader_value("Base Color", random_gold_color)
            except AttributeError:
                print(f"Error setting Base Color for material {mat.get_name()}")
        
        # Set random shader values for the material
        try:
            mat.set_principled_shader_value("Specular IOR Level", random.uniform(0, 1))
            mat.set_principled_shader_value("Roughness", 0.4)
            mat.set_principled_shader_value("Metallic", 1)
        except AttributeError:
            print(f"Error setting shader value for material {mat.get_name()}")

    # Set random location and rotation for the object
    obj.set_location(np.random.uniform([-2, -2, -2], [2, 2, 2]))
    obj.set_scale(np.random.uniform([0.5, 0.5, 0.5], [1.5, 1.5, 1.5]))
    obj.set_rotation_euler(np.random.uniform([0, 0, 0], [2*np.pi, 2*np.pi, 2*np.pi]))
    obj.set_shading_mode(random.choice(["FLAT", "SMOOTH", "AUTO"]), angle_value=random.uniform(20, 45))


def add_additional_objects():
    num = random.randint(3, 5)
    for _ in range(num):  # Add random objects in a random amount of times.
        # Add a cube, sphere, or random geometry as additional objects that interact with the medical instruments.
        obj_type = random.choice(['SPHERE', 'CONE', 'CYLINDER', 'CUBE', 'PLANE', 'MONKEY'])
        obj = bproc.object.create_primitive(obj_type)
        
        # Randomly place objects around the scene
        obj.set_location([
            random.uniform(-4, 4),  # X-axis range
            random.uniform(-4, 4),  # Y-axis range
            random.uniform(0, 3)    # Z-axis range (to be above the ground)
        ])
        
        # Random scaling
        obj.set_scale([
            random.uniform(0.05, 1),  # Scale factor for X-axis
            random.uniform(0.05, 1),  # Scale factor for Y-axis
            random.uniform(0.05, 1)   # Scale factor for Z-axis
        ])
        
        # Assign a random color, material and roughness to the object
        obj_material = bproc.material.create("random_material")
        obj_material.set_principled_shader_value("Base Color", [
            random.uniform(0, 1),  # R
            random.uniform(0, 1),  # G
            random.uniform(0, 1),  # B
            1.0                    # Alpha
        ])
        obj_material.set_principled_shader_value("Roughness", random.uniform(0.2, 0.6))
        obj.replace_materials(obj_material)
        # Assign the background category to the new objects by not setting the category ID
        obj.set_cp("category_id", 0)


def set_lights(objects):
    # Randomize lighting conditions
    num_lights = random.randint(1, 3)
    # In the case of only one object, set the light around the object
    obj1_location = objects[0].get_location()
    center_location = obj1_location
    radius_min, radius_max = 40, 60

    # In the case of more than one object, set the light around the center of the first two objects
    if len(objects) >= 2:
        obj2_location = objects[1].get_location()
        # Calculate center and distance between objects
        center_location = (obj1_location + obj2_location) / 2

    for i in range(num_lights):
        # Create a light object and set its type and color.
        light = bproc.types.Light()
        light_types = ["POINT", "SUN", "SPOT", "AREA"]
        light.set_type(random.choice(light_types))
        light.set_color(np.random.uniform([0.5, 0.5, 0.5], [1.0, 1.0, 1.0]))

        if num_lights == 1:  # If there is only one main light, set the energy to a high value.
            lower, upper = 500, 1000
        elif i == 0:  # Set the energy of the main light to a higher value, when there are other lights in the scene.
            lower, upper = 800, 1000
        else:  # Set the energy of the additional lights to a lower value.
            lower, upper = 200, 500
        light.set_energy(random.uniform(lower, upper))

        # Set the location of the light around the objects
        light.set_location(bproc.sampler.shell(
                                            center=center_location,
                                            radius_min=radius_min,
                                            radius_max=radius_max,
                                            elevation_min=1,
                                            elevation_max=90
                                            ))


def load_camera_parameters(json_path):
    """ Load the camera parameters from json file. """
    with open(json_path, 'r') as f:
        camera_params = json.load(f)
    return camera_params


def initial_camera_setup():
    # Load camera parameters from camera.json
    camera_params = load_camera_parameters(os.path.join(resources_dir, "camera.json"))

    # Extract the intrinsic camera parameters
    fx, fy, cx, cy = camera_params["fx"], camera_params["fy"], camera_params["cx"], camera_params["cy"]
    image_width, image_height = camera_params["width"], camera_params["height"]

    # Set up the camera intrinsics using fx, fy, cx, cy (focal lengths and principal point)
    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])
    bproc.camera.set_intrinsics_from_K_matrix(K, image_width, image_height)


def sample_hdri_background():
    # Randomly choose and set a background image from the HDRI directory
    img_directory = os.path.join(hdri_dir, random.choice(os.listdir(hdri_dir)))  # Choose a random hdri directory (that contains the image)
    img_name = random.choice(os.listdir(img_directory))  # Take the image from the chosen directory.
                                                         # The randomization is to avoid errors if the images within the folder have a different name,
                                                         # or if the folder contains more than one image file.
    img_path = os.path.join(img_directory, img_name)

    # Ensures that the world has a node tree (for error-checking purposes).
    world = bpy.context.scene.world
    if world.node_tree is None:
        world.use_nodes = True  # Enable node tree if it's not set
    bproc.world.set_world_background_hdr_img(img_path)

    # Set a random world lighting strength
    bpy.data.worlds["World"].node_tree.nodes["Background"].inputs[1].default_value = np.random.uniform(0.1, 1.5)


def sampling_camera_position(objects, camera_tries, camera_successes):
    flag = True
    camera_tries += 1

    # In the case of only one object, set the camera around the object
    obj1_location = objects[0].get_location()
    center_location = obj1_location
    radius_min, radius_max = 10, 30

    # In the case of more than one object, set the camera around the center of the first two objects
    if len(objects) >= 2:
        obj2_location = objects[1].get_location()
        # Calculate center and distance between objects
        center_location = (obj1_location + obj2_location) / 2
        distance_between_objects = np.linalg.norm(obj1_location - obj2_location)
        # Set radius based on object distance
        radius_max = max(distance_between_objects * 3, 30)

    # Sample random camera location that's around the object.
    location = bproc.sampler.shell(
        center=center_location,
        radius_min=radius_min,
        radius_max=radius_max,
        elevation_min=-90,
        elevation_max=90
    )
    # Compute rotation based lookat point which is placed randomly around the objects
    poi = center_location + np.random.uniform([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])
    # Compute rotation based on vector going from location towards poi
    rotation_matrix = bproc.camera.rotation_from_forward_vec(poi - location, inplane_rot=np.random.uniform(-0.7854, 0.7854))
    # Add homog cam pose based on location and rotation
    cam2world_matrix = bproc.math.build_transformation_mat(location, rotation_matrix)
    # Only add camera pose if object is still visible
    if (objects[0] in bproc.camera.visible_objects(cam2world_matrix))\
    or ((len(objects) >= 2) and (objects[1] in bproc.camera.visible_objects(cam2world_matrix))):
        bproc.camera.add_camera_pose(cam2world_matrix)
        camera_successes += 1
    else:
        flag = False
    return camera_tries, camera_successes, flag


def convert_hdf5_to_images(hdf5_format_dir, jpg_format_dir):
    for i in range(len(os.listdir(hdf5_format_dir))):
        # Load the HDF5 file
        file = str(i) + ".hdf5"
        file_path = os.path.join(hdf5_format_dir, file)
        # Create the directory that will contain the JPEG images, and set the file paths.
        os.makedirs(jpg_format_dir, exist_ok=True)
        colors_dir = os.path.join(jpg_format_dir, str(i) + "_color.jpg")
        segmaps_dir = os.path.join(jpg_format_dir, str(i) + "_segmaps.jpg")

        with h5py.File(file_path, 'r') as file:
            # Read the 'colors' dataset and save it as a JPEG image.
            colors = file['colors'][:]
            color_img = Image.fromarray(colors, 'RGB')
            color_img.save(colors_dir, "JPEG")
            
            # Read the 'category_id_segmaps' dataset.
            segmaps = file['category_id_segmaps'][:]
            # Normalize and map the segmaps to a color range for visibility.
            segmaps_normalized = (segmaps - segmaps.min()) / (segmaps.max() - segmaps.min())
            segmaps_colormap = (cm.viridis(segmaps_normalized)[:, :, :3] * 255).astype(np.uint8)
            # Save the segmaps as a JPEG image.
            segmaps_img = Image.fromarray(segmaps_colormap)
            segmaps_img.save(segmaps_dir, "JPEG")

# Bounding box drawing
def draw_box_and_record(image, center, color, labels, class_id, image_shape, size=5):
    x, y = center
    pt1 = (int(x - size), int(y - size))
    pt2 = (int(x + size), int(y + size))
    cv2.rectangle(image, pt1, pt2, color, thickness=1)

    # YOLO normalized format
    img_h, img_w = image_shape
    box_w = box_h = size * 2
    x_center = x / img_w
    y_center = y / img_h
    w_norm = box_w / img_w
    h_norm = box_h / img_h

    labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")

# YOLO Pose keypoints extraction
def hdf5_to_poses():
    base_path = "/home/student/CV/output"
    hdf5_dir = os.path.join(base_path, "hdf5_format")
    jpg_dir = os.path.join(base_path, "jpg_format")

    for i in range(NUM_IMAGES):  # Adjust range as needed
        print(f"🔄 Processing index: {i}")

        hdf5_path = os.path.join(hdf5_dir, f"{i}.hdf5")
        color_path = os.path.join(jpg_dir, f"{i}_color.jpg")
        output_img_path = os.path.join(jpg_dir, f"{i}_pose_keypoints.jpg")
        label_path = os.path.join(jpg_dir, f"{i}_pose_keypoints.txt")

        if not os.path.exists(hdf5_path) or not os.path.exists(color_path):
            print(f"⚠️ Skipping {i} – missing files")
            continue

        color_img = cv2.imread(color_path)
        img_h, img_w = color_img.shape[:2]
        labels = []

        with h5py.File(hdf5_path, 'r') as f:
            instance_map = f["category_id_segmaps"][:]
            metadata_raw = f["instance_attribute_maps"][()]
            metadata = json.loads(metadata_raw.decode('utf-8'))

        for inst in metadata:
            idx = inst["idx"]
            cat_id = inst["category_id"]
            mask = (instance_map == idx).astype(np.uint8)

            if np.sum(mask) == 0:
                continue

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue

            cnt = max(contours, key=cv2.contourArea)
            if len(cnt) < 2:
                continue

            pts = cnt.squeeze()
            if pts.ndim != 2:
                continue

            if cat_id == -1:
                dist_mat = cdist(pts, pts)
                i1, j1 = np.unravel_index(np.argmax(dist_mat), dist_mat.shape)
                p1, p2 = pts[i1], pts[j1]
                draw_box_and_record(color_img, p1, (0, 0, 255), labels, 0, (img_h, img_w))
                draw_box_and_record(color_img, p2, (0, 0, 255), labels, 0, (img_h, img_w))

            elif cat_id in [1, 2]:
                dist_mat = cdist(pts, pts)
                i1, j1 = np.unravel_index(np.argmax(dist_mat), dist_mat.shape)
                p1, p2 = pts[i1], pts[j1]
                draw_box_and_record(color_img, p1, (0, 0, 255), labels, 0, (img_h, img_w))
                draw_box_and_record(color_img, p2, (0, 0, 255), labels, 0, (img_h, img_w))

                main_vec = p2 - p1
                perp_vec = np.array([-main_vec[1], main_vec[0]])
                perp_vec = perp_vec / np.linalg.norm(perp_vec)

                projections = pts @ perp_vec
                idx_min = np.argmin(projections)
                idx_max = np.argmax(projections)
                p3 = pts[idx_min]
                p4 = pts[idx_max]

                dist_p3 = min(np.linalg.norm(p3 - p1), np.linalg.norm(p3 - p2))
                dist_p4 = min(np.linalg.norm(p4 - p1), np.linalg.norm(p4 - p2))

                chosen_point = p3 if dist_p3 >= dist_p4 else p4
                draw_box_and_record(color_img, chosen_point, (0, 0, 255), labels, 0, (img_h, img_w))

                try:
                    kmeans = KMeans(n_clusters=2, random_state=0).fit(pts)
                    for center in kmeans.cluster_centers_:
                        c = tuple(np.round(center).astype(int))
                        draw_box_and_record(color_img, c, (0, 255, 255), labels, 1, (img_h, img_w))
                except:
                    pass

        cv2.imwrite(output_img_path, color_img)
        print(f"✅ Saved image: {output_img_path}")

        with open(label_path, 'w') as f:
            f.write('\n'.join(labels))
        print(f"📝 Saved labels: {label_path}")

def Yolo_data_set_format():
    source_dir = "/home/student/SYSY/output/jpg_format"
    target_base_dir = "/home/student/SYSY/train_val_split_try"
    train_images_dir = os.path.join(target_base_dir, "train/images")
    train_labels_dir = os.path.join(target_base_dir, "train/labels")
    val_images_dir = os.path.join(target_base_dir, "val/images")
    val_labels_dir = os.path.join(target_base_dir, "val/labels")

    os.makedirs(train_images_dir, exist_ok=True)
    os.makedirs(train_labels_dir, exist_ok=True)
    os.makedirs(val_images_dir, exist_ok=True)
    os.makedirs(val_labels_dir, exist_ok=True)

    def parse_pose_keypoints(label_path, img_w=640, img_h=384):
        with open(label_path, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]
        objects = []
        for i in range(0, len(lines), 5):
            object_lines = lines[i:i+5]
            if len(object_lines) < 5:
                continue
            xs, ys, keypoints = [], [], []
            class_id = int(object_lines[0].split()[0])
            for kp_line in object_lines:
                parts = list(map(float, kp_line.split()))
                x, y = parts[1], parts[2]
                v = 2
                xs.append(x)
                ys.append(y)
                keypoints.extend([f"{x:.6f}", f"{y:.6f}", str(v)])
            x_min, y_min = min(xs), min(ys)
            x_max, y_max = max(xs), max(ys)
            x_center = (x_min + x_max) / 2
            y_center = (y_min + y_max) / 2
            w = x_max - x_min
            h = y_max - y_min
            line = f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f} " + " ".join(keypoints)
            objects.append(line)
        return objects

    def process_files(file_list, img_target_dir, lbl_target_dir):
        for fname in file_list:
            base_name = fname.replace("_pose_keypoints.txt", "")
            image_src = os.path.join(source_dir, f"{base_name}_color.jpg")
            label_src = os.path.join(source_dir, fname)
            if not os.path.exists(image_src):
                print(f"❌ Image missing: {image_src}")
                continue
            image_dst = os.path.join(img_target_dir, f"{base_name}.jpg")
            shutil.copy(image_src, image_dst)
            label_dst = os.path.join(lbl_target_dir, f"{base_name}.txt")
            pose_lines = parse_pose_keypoints(label_src)
            with open(label_dst, 'w') as f:
                f.write("\n".join(pose_lines))
            print(f"✅ Processed: {base_name}")

    def filter_invalid_labels(images_dir, labels_dir, expected_cols=20):
        removed = 0
        kept = 0
        for label_file in glob.glob(os.path.join(labels_dir, "*.txt")):
            with open(label_file, 'r') as f:
                lines = [line.strip() for line in f if line.strip()]
            valid = all(len(line.split()) == expected_cols for line in lines)
            base_name = os.path.splitext(os.path.basename(label_file))[0]
            if not valid:
                for ext in [".jpg", ".png"]:
                    image_path = os.path.join(images_dir, base_name + ext)
                    if os.path.exists(image_path):
                        os.remove(image_path)
                os.remove(label_file)
                removed += 1
                print(f"❌ Removed corrupt sample: {base_name}")
            else:
                kept += 1
        print(f"✅ Filtering done: kept {kept}, removed {removed}")

    # === Execution ===
    all_files = [f for f in os.listdir(source_dir) if f.endswith("_pose_keypoints.txt")]
    random.shuffle(all_files)
    split_idx = int(len(all_files) * 0.8)
    train_files = all_files[:split_idx]
    val_files = all_files[split_idx:]

    process_files(train_files, train_images_dir, train_labels_dir)
    process_files(val_files, val_images_dir, val_labels_dir)
    filter_invalid_labels(train_images_dir, train_labels_dir)
    filter_invalid_labels(val_images_dir, val_labels_dir)

    print("🏁 Dataset split complete: Train =", len(train_files), "Val =", len(val_files))

def main(args):
    if args.debug:
        # Debugging if specified
        debugpy.listen(5678)
        debugpy.wait_for_client()

    # Initialize BlenderProc
    bproc.init()

    # Set up scene: background, lighting, and instruments
    camera_tries, camera_successes = 0, 0
    while (camera_tries < 10000) and (camera_successes < args.num_images):  # Generate specified number of images
        # Clear all key frames from the previous run
        bproc.utility.reset_keyframes()
        bproc.clean_up()

        # Load the surgical instruments, set their appearance and location.
        instruments = load_instruments()
        for inst in instruments:
            set_instruments_appearance_and_location(inst)

        # Add additional objects to the scene that interact with the instruments.
        add_additional_objects()
        
        # Set up lights in the scene.
        set_lights(instruments)
        
        # Set up initial camera parameters.
        initial_camera_setup()
        
        # Choose a random background for the scene.
        sample_hdri_background()
        
        # Sample camera positions around the objects
        flag = False
        while not flag:
            camera_tries, camera_successes, flag = sampling_camera_position(instruments, camera_tries, camera_successes)

        # Set the maximum number of samples for rendering to speed up the process
        bproc.renderer.set_max_amount_of_samples(10)
        
        # Disable transparency so the background becomes opaque
        bproc.renderer.set_output_format(enable_transparency=False)

        # Enable segmentation masks (per class and per instance)
        bproc.renderer.enable_segmentation_output(map_by=['category_id'])

        bproc.renderer.set_denoiser("OPTIX")
        bproc.renderer.set_noise_threshold(0.05)

        # Render the image and segmentation mask
        data = bproc.renderer.render()

        # Save images and masks in HDF5 format    
        hdf5_format_dir = os.path.join(output_dir, 'hdf5_format/')
        bproc.writer.write_hdf5(hdf5_format_dir, data, append_to_existing_output=True)

    # Convert HDF5 files to JPEG format
    convert_hdf5_to_images(hdf5_format_dir, os.path.join(output_dir, 'jpg_format/'))

    # Creat poses and boxing
    hdf5_to_poses()

    # Creat Training and Validation sets in YOLO format
    Yolo_data_set_format()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-b', '--blender', action='store_true', help="Run in Blender")
    parser.add_argument('-d', '--debug', action='store_true', help="Enable debugging")
    parser.add_argument('-n', '--num_images', type=int, default=NUM_IMAGES, help="Number of images to generate")
    try:
        args = parser.parse_args()
    except SystemExit:
        args = argparse.Namespace(blender=True, debug=False, num_images=NUM_IMAGES)
    main(args)


