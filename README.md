# Offline ADAS Multi-Object Tracking Pipeline

Clone the repository:

```bash
cd "$HOME"
git clone git@github.com:assistive-autonomy/offline-adas-MOT.git
cd offline-adas-MOT
```

Download the [NVIDIA BEVFusion model archive](https://nvidia.box.com/shared/static/t1t67uytge97tn4q7xteehtauutaqxz7). Follow NVIDIA's
[CUDA-BEVFusion instructions](https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution/tree/master/CUDA-BEVFusion)
to build BEVFusion and generate the TensorRT plans on the GPU that will run
the pipeline. Make the resulting Docker image available as
`deepstream-triton-bevfusion:9.1`.

Copy the five generated runtime files into the repository:

```bash
MODEL_SOURCE="/absolute/path/to/resnet50int8"
MODEL_TARGET="$HOME/offline-adas-MOT/ds3d/deepstream-3d-lidar-sensor-fusion/bevfusion/model_root/model/resnet50int8"

mkdir -p "$MODEL_TARGET/build"
cp "$MODEL_SOURCE/lidar.backbone.xyz.onnx" "$MODEL_TARGET/"
cp "$MODEL_SOURCE/build/"{camera.backbone.plan,camera.vtransform.plan,fuser.plan,head.bbox.plan} \
  "$MODEL_TARGET/build/"
```

Build the ROS 2 workspace after cloning, moving, or renaming the repository:

```bash
cd "$HOME/offline-adas-MOT"
./scripts/build_ros_workspace.sh
```

Run the complete pipeline from an absolute FastLIO bag path:

```bash
cd "$HOME/offline-adas-MOT/ds3d/deepstream-3d-lidar-sensor-fusion/ros2/bevfusion_full_pipeline"
./run_full_pipeline.sh "/absolute/path/to/INPUT_BAG"
```

On EIDF, where ROS 2 Jazzy runs in the dedicated orchestration container, use
the repository-level wrapper instead:

```bash
cd "$HOME/workspaces/offline-adas-MOT"
./run_full_pipeline_docker.sh "/absolute/path/to/INPUT_BAG"
```

The Docker wrapper always writes pipeline outputs under
`/mnt/data/bevfusion_data/output`. It derives the output name from the input;
for example, `/mnt/data/slam_output` produces
`/mnt/data/bevfusion_data/output/slam_output_bev_tracked`.

Both commands build the three ROS 2 packages in the repository-level
`bevfusion_pipeline_ws`. The native command writes the final
`INPUT_BAG_bev_tracked` bag and JSON files beside the input bag; the EIDF
Docker wrapper uses the fixed output directory described above.

To view a completed bag, open a new terminal and run:

```bash
source /opt/ros/jazzy/setup.bash
source "$HOME/offline-adas-MOT/bevfusion_pipeline_ws/install/setup.bash"

ros2 launch bevfusion_full_pipeline view_tracking.launch.py \
  bag:="/absolute/path/to/INPUT_BAG_bev_tracked" \
  rate:=1.0 \
  loop:=true \
  start_paused:=true \
  keyboard_controls:=true \
  ego:=0 \
  marker_delay_ms:=50.0 \
  visualization_only:=true \
  right_lidar_stamp_offset_ms:=10.0
```

Licensed under the [Apache License 2.0](LICENSE).
