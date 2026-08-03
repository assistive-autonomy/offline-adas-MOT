function Tracks = tracking(frames)
%% Initialize tracks from detections at time 1
D = rmfield(frames{1}.detections(:),{'object_id','route_name'});
K = numel(frames);
Tracks = repmat({NaN},numel(D),K);
Tracks(:,1) = num2cell(D);
num = numel(frames);

%% param declaration
miss_detect_tresh = [4 8 6];
assiengment_cost_tresh = [1 4 4]; % pedesterian, vehicles, bicycles and motorcycles
motion_th = [0.05 .3 .2]; % pedesterian, vehicles, bicycles and motorcycles
smoothing_window = 10;
min_length_track = 2;
min_mov_ped_threshold = .2; 
clear_static_overlap_treshhold = .25;
maximum_gap  = 2; % maximum gap [s]
position_error  = 1; % position error [m]
speed_error  = 2; % speed error [m/s]
yaw_error = pi/4; % [rad]
alpha_position=.5;
alpha_ori=pi/6;
%% main tracking 
for k = 2:num
    Tracks  = update_tracks(Tracks, frames{k}.detections(:), k, miss_detect_tresh, assiengment_cost_tresh);
end

Tracks = track_correction(Tracks,motion_th,smoothing_window,min_length_track, min_mov_ped_threshold);
Tracks = clear_static_overlap(Tracks,clear_static_overlap_treshhold,alpha_position,alpha_ori);
Tracks = resolve_final_fragmentaion(Tracks,maximum_gap,position_error,speed_error,yaw_error, smoothing_window,min_mov_ped_threshold);
Tracks = final_class_adjustment(Tracks);