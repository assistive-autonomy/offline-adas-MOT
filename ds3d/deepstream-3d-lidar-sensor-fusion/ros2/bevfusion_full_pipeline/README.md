# Full BEVFusion tracking pipeline

## 1. Run the complete pipeline

The wrapper builds all three ROS 2 packages and runs every stage from the
original FastLIO bag through the final bag containing 3D tracks:

```bash
cd "$HOME/deepstream91_beta/ds3d/deepstream-3d-lidar-sensor-fusion/ros2/bevfusion_full_pipeline"

./run_full_pipeline.sh \
  "/absolute/path/to/INPUT_BAG"
```

The final bag is written beside the input as `INPUT_NAME_bev_tracked/`.
Every existing BEV-bag record is verified byte-for-byte; one
`/bevfusion/tracks` message is added for each detection frame. A stale
previous final bag is replaced automatically only after the newly generated
bag passes the same verification.

## 2. Source the built ROS 2 workspace

Do this in every new terminal before using `ros2 launch`. Running the wrapper
cannot change the environment of the parent terminal.

```bash
source /opt/ros/jazzy/setup.bash
source "$HOME/deepstream91_beta/bevfusion_pipeline_ws/install/setup.bash"

ros2 pkg prefix bevfusion_full_pipeline
```

The last command must print a path under
`$HOME/deepstream91_beta/bevfusion_pipeline_ws/install`. If it reports
`Package 'bevfusion_full_pipeline' not found`, the second `source` command was
not run successfully.

## 3. Launch playback and RViz

This displays the 3D tracks with track IDs and classes, `/cloud_registered`,
the path, all four LiDAR point clouds, and the six RGB camera detection
overlays. It opens a main 3D tracking RViz window and a lightweight camera
mosaic RViz window:

```bash
ros2 launch bevfusion_full_pipeline view_tracking.launch.py \
  bag:="/absolute/path/to/INPUT_BAG_bev_tracked" \
  rate:=1.0 \
  loop:=true \
  start_paused:=true \
  keyboard_controls:=true \
  ego:=18 \
  marker_delay_ms:=50.0 \
  visualization_only:=true \
  right_lidar_stamp_offset_ms:=10.0
```

Press **Space** in the terminal running `ros2 launch` to continue or pause
playback. The launch reconnects rosbag to that terminal so its native keyboard
controls work. RViz itself does not receive rosbag keyboard input, so if the
RViz window has focus, click the launch terminal before pressing Space.

The bag stores six JPEG topics such as
`/bevfusion/cameras/fsp_l/detections/compressed`. The launch file combines
their newest frames into a labelled 3-by-2 RGB detection mosaic on
`/bevfusion/cameras/detections/mosaic`. Using one rate-limited raw image keeps
RViz responsive and keeps its subscription alive when looping playback resets
simulated time. Because the source streams are volatile, playback must advance
past a camera frame before the mosaic appears. Starting paused therefore shows
an empty image panel until Space is pressed.

The full set of supported launch parameters is:

- `bag` (required): absolute path to the completed `*_bev_tracked` bag
- `rate:=1.0`: rosbag playback-rate multiplier; for example, `0.5` is half
  speed and `2.0` is double speed
- `loop:=true`: restart playback when the bag finishes
- `start_paused:=false`: start playback paused when set to `true`
- `keyboard_controls:=true`: enable Space pause/resume in the launch terminal
- `ego:=0`: hide the selected track completely from the RViz visualization;
  for example, `ego:=18` removes track 18's filled cuboid, wireframe box, and
  track/class/speed label in every frame. Zero disables filtering.
- `marker_delay_ms:=50.0`: short wall-time delay applied only to the RViz
  tracking markers, allowing the much larger point clouds to finish their
  intensity conversion and GPU upload before the next view is rendered.
  Original marker timestamps are preserved. Use `0` to disable the delay.
- `visualization_only:=true`: play only the 16 topics used by the 3D and camera
  RViz windows. Set this to `false` only when another subscriber needs all
  unrelated bag topics during the same playback.
- `right_lidar_stamp_offset_ms:=10.0`: adjust only the right-LiDAR
  visualization timestamp. Its recorded stamp is approximately 8.5 ms newer
  than the latest global pose, so RViz otherwise discards it immediately.
  The original right-LiDAR topic and bag message remain unchanged. Use `0` to
  disable the correction.

The RViz rendering frame rate is fixed at 30 FPS in the RViz configuration.
The `rate` parameter controls bag playback speed, not RViz rendering FPS.

The launch starts both RViz windows and the visualization relays before
starting the rosbag player, then gives DDS another 0.5 seconds to discover the
existing subscriptions before publishing the first frame. Point-cloud displays use latest-frame queues
(`keep_last`, depth 1) with reliable delivery, preventing a backlog while
still protecting the large LiDAR messages from best-effort packet loss. This
affects playback visualization only; no record is removed from or changed
inside the bag.

All four raw LiDAR displays use RViz's `Flat Squares` style. They and
`/cloud_registered` use their `intensity` field with explicit
`Min Intensity: 0` and `Max Intensity: 80` values. RViz has a native rainbow
intensity palette, which is enabled; standard RViz does not provide
Foxglove's Turbo palette.

The ego filter is visualization-only: it relays `/bevfusion/tracks` to
`/bevfusion/tracks_filtered` after removing the selected track's three RViz
markers and applying the requested display delay. It does not modify the bag,
detection results, tracking results, timestamps, or any other track.

The visualization relay republishes only the right cloud on
`/sensor/lidar/right/points_rviz` with the timestamp correction. The other
three raw LiDAR displays continue using their original topics and canonical
`/tf`; `/tf`, `/tf_static`, and every source point-cloud message are unchanged.

There must be no space after `bag:=`. Use `$HOME`, not `~`, because shell tilde
expansion does not work in the middle of a `bag:=...` argument. Do not add a
period after the bag directory or MCAP filename.
