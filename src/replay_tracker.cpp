// Phase 4.6 A2: Offline frozen-detection tracker replay using production src/tracker.h.
// Reads frozen pre-association detections (conf >= 0.05) and frozen per-frame schedule
// decisions from trace.csv, guaranteeing zero feedback from tracker into detection scheduling.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <opencv2/imgcodecs.hpp>
#include "tracker.h"

struct FrozenFrameInfo {
    int frame_idx = 0;
    double ts_s = 0.0;
    bool did_infer = false;
};

static std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> out;
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) out.push_back(tok);
    return out;
}

int main(int argc, char** argv) {
    std::string trace_path, dets_path, out_path, img_dir;
    std::string tracker_mode = "kalman";
    float high_conf = 0.35f;
    float low_conf = 0.10f;
    double max_pred_age = 0.30;
    int width = 1920, height = 1080;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--trace") trace_path = next();
        else if (a == "--dets") dets_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--img-dir") img_dir = next();
        else if (a == "--tracker-mode") tracker_mode = next();
        else if (a == "--high-conf") high_conf = std::stof(next());
        else if (a == "--low-conf") low_conf = std::stof(next());
        else if (a == "--max-pred-age") max_pred_age = std::stod(next());
        else if (a == "--width") width = std::stoi(next());
        else if (a == "--height") height = std::stoi(next());
    }
    if (trace_path.empty() || dets_path.empty() || out_path.empty()) {
        std::cerr << "Usage: replay_tracker --trace <trace.csv> --dets <filtered_dets.csv> --out <out.csv> "
                     "[--img-dir <dir>] [--tracker-mode kalman|legacy] [--high-conf 0.35] [--low-conf 0.10] [--max-pred-age 0.30]\n";
        return 2;
    }

    std::vector<std::string> img_files;
    if (!img_dir.empty()) {
        namespace fs = std::filesystem;
        for (const auto& entry : fs::directory_iterator(img_dir)) {
            if (!entry.is_regular_file()) continue;
            std::string ext = entry.path().extension().string();
            for (auto& ch : ext) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
                img_files.push_back(entry.path().string());
            }
        }
        std::sort(img_files.begin(), img_files.end());
    }

    // 1. Load frozen frame schedule & timestamps from trace.csv
    std::vector<FrozenFrameInfo> frames;
    {
        std::ifstream tf(trace_path);
        std::string hdr, line;
        std::getline(tf, hdr);
        auto cols = split_csv(hdr);
        int i_fr = 0, i_ts = 1, i_act = 11;
        for (int k = 0; k < (int)cols.size(); ++k) {
            if (cols[k] == "frame_idx") i_fr = k;
            else if (cols[k] == "ts_ms") i_ts = k;
            else if (cols[k] == "det_action") i_act = k;
        }
        while (std::getline(tf, line)) {
            if (line.empty()) continue;
            auto c = split_csv(line);
            if ((int)c.size() <= std::max({i_fr, i_ts, i_act})) continue;
            FrozenFrameInfo fi;
            fi.frame_idx = std::stoi(c[i_fr]);
            fi.ts_s = std::stod(c[i_ts]) / 1000.0;
            const std::string& act = c[i_act];
            fi.did_infer = (act == "MOTION" || act == "CRUISE" || act == "ALWAYS");
            frames.push_back(fi);
        }
    }

    // 2. Load frozen pre-association detections (filtered down to low_conf=0.05)
    std::map<int, std::vector<Detection>> frozen_dets;
    {
        std::ifstream df(dets_path);
        std::string hdr, line;
        std::getline(df, hdr);
        while (std::getline(df, line)) {
            if (line.empty()) continue;
            auto c = split_csv(line);
            if (c.size() < 10) continue;
            // frame_idx,ts_ms,track_id,class_id,label,conf,x,y,w,h,is_new_infer,is_predicted,is_cached
            int fr = std::stoi(c[0]);
            Detection d;
            d.class_id = std::stoi(c[3]);
            d.label = c[4];
            d.confidence = std::stof(c[5]);
            d.box = cv::Rect(std::stoi(c[6]), std::stoi(c[7]), std::stoi(c[8]), std::stoi(c[9]));
            d.track_id = 0;
            d.is_predicted = false;
            if (d.confidence >= low_conf) {
                frozen_dets[fr].push_back(d);
            }
        }
    }

    // 3. Replay strictly through production Tracker
    Tracker tracker;
    std::vector<Detection> last_dets;
    std::ofstream out(out_path);
    out << "frame_idx,ts_ms,track_id,class_id,label,conf,x,y,w,h,is_new_infer,is_predicted,is_cached\n";

    double total_trk_ms = 0.0;
    std::vector<double> trk_times;
    trk_times.reserve(frames.size());
    cv::Size bounds(width, height);

    for (const auto& fi : frames) {
        cv::Mat color_bgr;
        if (fi.did_infer && !img_files.empty() && fi.frame_idx >= 1 && (size_t)fi.frame_idx <= img_files.size()) {
            color_bgr = cv::imread(img_files[fi.frame_idx - 1], cv::IMREAD_COLOR);
        }
        auto t0 = std::chrono::steady_clock::now();
        if (fi.did_infer) {
            auto it = frozen_dets.find(fi.frame_idx);
            std::vector<Detection> boxes = (it != frozen_dets.end()) ? it->second : std::vector<Detection>{};
            last_dets = tracker.update(fi.ts_s, std::move(boxes), high_conf, color_bgr);
        } else {
            if (tracker_mode == "kalman") {
                last_dets = tracker.predict_only(fi.ts_s, bounds, max_pred_age);
            }
            // legacy mode holds last_dets unchanged (cached)
        }
        double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        total_trk_ms += dt_ms;
        trk_times.push_back(dt_ms);

        for (const auto& d : last_dets) {
            int is_new = fi.did_infer ? 1 : 0;
            int is_pred = d.is_predicted ? 1 : 0;
            int is_cache = (!fi.did_infer && !d.is_predicted) ? 1 : 0;
            out << fi.frame_idx << "," << std::fixed << std::setprecision(3) << (fi.ts_s * 1000.0) << "," << d.track_id << ","
                << d.class_id << "," << d.label << "," << std::setprecision(4) << d.confidence << ","
                << d.box.x << "," << d.box.y << "," << d.box.width << "," << d.box.height << ","
                << is_new << "," << is_pred << "," << is_cache << "\n";
        }
    }
    std::sort(trk_times.begin(), trk_times.end());
    double p95 = trk_times.empty() ? 0.0 : trk_times[std::min(trk_times.size() - 1, (size_t)(trk_times.size() * 0.95))];
    std::cout << "{\"frames\":" << frames.size()
              << ",\"tracker_mode\":\"" << tracker_mode << "\""
              << ",\"low_conf\":" << low_conf
              << ",\"max_pred_age\":" << max_pred_age
              << ",\"track_mean_ms\":" << (total_trk_ms / std::max<size_t>(1, frames.size()))
              << ",\"track_p95_ms\":" << p95 << "}\n";
    return 0;
}
