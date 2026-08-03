# DeepStream 9.1 BEVFusion tracking pipeline

Clone the repository:

```bash
cd "$HOME"
git clone git@github.com:assistive-autonomy/adas-multi-object-tracking.git
cd adas-multi-object-tracking
```

Download the [NVIDIA BEVFusion model archive](https://nvidia.box.com/shared/static/t1t67uytge97tn4q7xteehtauutaqxz7). Follow NVIDIA's
[CUDA-BEVFusion instructions](https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution/tree/master/CUDA-BEVFusion)
to build BEVFusion and generate the TensorRT plans on the GPU that will run
the pipeline. Make the resulting Docker image available as
`deepstream-triton-bevfusion:9.1`.

Copy the five generated runtime files into the repository:

```bash
MODEL_SOURCE="/absolute/path/to/resnet50int8"
MODEL_TARGET="$HOME/adas-multi-object-tracking/ds3d/deepstream-3d-lidar-sensor-fusion/bevfusion/model_root/model/resnet50int8"

mkdir -p "$MODEL_TARGET/build"
cp "$MODEL_SOURCE/lidar.backbone.xyz.onnx" "$MODEL_TARGET/"
cp "$MODEL_SOURCE/build/"{camera.backbone.plan,camera.vtransform.plan,fuser.plan,head.bbox.plan} \
  "$MODEL_TARGET/build/"
```

Run the complete pipeline from an absolute FastLIO bag path:

```bash
cd "$HOME/adas-multi-object-tracking/ds3d/deepstream-3d-lidar-sensor-fusion/ros2/bevfusion_full_pipeline"
./run_full_pipeline.sh "/absolute/path/to/INPUT_BAG"
```

The command builds the three ROS 2 packages in
`$HOME/adas-multi-object-tracking/bevfusion_pipeline_ws`. The final
`INPUT_BAG_bev_tracked` bag and JSON files are written beside the input bag.

To view a completed bag, open a new terminal and run:

```bash
source /opt/ros/jazzy/setup.bash
source "$HOME/adas-multi-object-tracking/bevfusion_pipeline_ws/install/setup.bash"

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
