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
`deepstream-triton-bevfusion:9.1` on a workstation or
`deepstream-triton-bevfusion:9.1-a100` on EIDF.

Copy the five generated runtime files into the repository:

```bash
MODEL_SOURCE="/absolute/path/to/resnet50int8"
MODEL_TARGET="$HOME/offline-adas-MOT/ds3d/deepstream-3d-lidar-sensor-fusion/bevfusion/model_root/model/resnet50int8"

mkdir -p "$MODEL_TARGET/build"
cp "$MODEL_SOURCE/lidar.backbone.xyz.onnx" "$MODEL_TARGET/"
cp "$MODEL_SOURCE/build/"{camera.backbone.plan,camera.vtransform.plan,fuser.plan,head.bbox.plan} \
  "$MODEL_TARGET/build/"
```

Configure the input bag and intermediate BEV output bag. The tracked
`config/full_pipeline_docker.yaml` contains the EIDF defaults. On another
machine, create the ignored local override and edit its two absolute paths:

```bash
cp config/full_pipeline_docker.yaml config/full_pipeline_docker.local.yaml
```

```yaml
input_bag: "/absolute/path/to/INPUT_BAG"
output_bag: "/absolute/path/to/INPUT_BAG_bev"
```

The local override takes precedence when present. `output_bag` is the
intermediate BEV bag; the final bag is created beside it with `_tracked`
appended, so do not include `_tracked` in the configured path.

Run the complete pipeline from the repository root:

```bash
cd "/absolute/path/to/offline-adas-MOT"
./run_full_pipeline_docker.sh
```

The wrapper requires host `python3` with PyYAML (`python3-yaml`) and builds the
ROS 2 workspace automatically. On a workstation with ROS 2 Jazzy it uses host
orchestration and `deepstream-triton-bevfusion:9.1`; otherwise it uses the EIDF
ROS container and `deepstream-triton-bevfusion:9.1-a100`. GPU-specific images,
TensorRT plans, models, build products, and the local YAML remain outside Git.

Before tracking, the pipeline removes a BEV self-detection whose top-view
footprint contains the sensor origin, then applies the pedestrian/vehicle
overlap filter. Final 3D tracks use one mean box size per track while retaining
each frame's detector-backed Z position and road-plane tilt.

To view a completed bag, open a new terminal and run:

```bash
source /opt/ros/jazzy/setup.bash
source "/absolute/path/to/offline-adas-MOT/bevfusion_pipeline_ws/install/setup.bash"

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

The RViz launch deskews all four raw LiDAR displays point by point with the
recorded FastLIO trajectory. This affects visualization only; the completed bag
and its timestamps remain unchanged. `right_lidar_stamp_offset_ms` remains an
accepted compatibility argument but is no longer applied to the deskewed cloud.

Licensed under the [Apache License 2.0](LICENSE).
