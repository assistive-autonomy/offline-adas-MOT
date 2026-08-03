clc; 
clear;
close all
addpath("../input detections/")
addpath("plots")

%% Read frame-by-frame detections from JSONL
fid = fopen('2026_02_25-12_32_53_dean_village-st_andrew_sq_82_fastlio_bev_detections.jsonl','r');
frames = {};
while ~feof(fid)
    line = strtrim(fgetl(fid));
    if ~isempty(line)
        frames{end+1} = jsondecode(line); %#ok<SAGROW>
    end
end
Tracks = tracking(frames);
export_tracking_results(frames,Tracks,'tracking_results.json');

