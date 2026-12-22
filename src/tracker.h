#pragma once
#include "trt_detector.h"
#include <algorithm>
#include <deque>
#include <array>
#include <map>
#include <set>

// A coarse chromatic histogram helps bridge missed detections during fast
// motion. Gray regions have no signature and use geometry alone.
using Appearance = std::array<float,64>;
inline Appearance signature(const cv::Mat& image, cv::Rect box) {
    Appearance out{};
    box &= cv::Rect(0,0,image.cols,image.rows);
    int count=0;
    int step=std::max(1,std::min(box.width,box.height)/40);
    for (int y=box.y;y<box.y+box.height;y+=step) {
        auto row=image.ptr<cv::Vec3b>(y);
        for (int x=box.x;x<box.x+box.width;x+=step) {
            auto c=row[x];
            if (std::max({c[0],c[1],c[2]})-std::min({c[0],c[1],c[2]})<36) continue;
            ++out[(c[0]/64)*16+(c[1]/64)*4+c[2]/64];
            ++count;
        }
    }
    if (count<20 || count*step*step<.03*box.area()) return {};
    for (float& v:out) v/=count;
    return out;
}

struct Track {
    Appearance appearance{};
    int id;
    Detection det;
    double seen;
    double last_det_time;
    int hits = 0;
    int predicted_streak = 0;
    cv::Point2f velocity{};
    std::deque<cv::Point> trail{};
    cv::KalmanFilter filter{8,4};
    static cv::Point center(cv::Rect r) { return (r.tl()+r.br()) * 0.5; }

    Track(int key, const Detection& d, double now): id(key), det(d), seen(now), last_det_time(now) {
        cv::setIdentity(filter.measurementMatrix);
        cv::setIdentity(filter.measurementNoiseCov, cv::Scalar(6));
        cv::setIdentity(filter.errorCovPost, cv::Scalar(12));
        for (int i=4;i<8;++i) filter.errorCovPost.at<float>(i,i)=250000;
        measurement(d).copyTo(filter.statePost.rowRange(0,4));
        remember(d,now);
    }
    static cv::Mat measurement(const Detection& d) {
        auto p=center(d.box);
        return (cv::Mat_<float>(4,1)<<p.x,p.y,d.box.width,d.box.height);
    }
    cv::Rect predict(float dt) {
        for (int i=0;i<4;++i) {
            filter.transitionMatrix.at<float>(i,i+4)=dt;
            filter.processNoiseCov.at<float>(i,i)=4;
            filter.processNoiseCov.at<float>(i+4,i+4)=50000*dt;
        }
        filter.predict();
        const float* p=filter.statePre.ptr<float>();
        int w=std::max(1,cvRound(p[2])), h=std::max(1,cvRound(p[3]));
        return {cvRound(p[0])-w/2,cvRound(p[1])-h/2,w,h};
    }
    void remember(const Detection& d, double now) {
        if (hits++) {
            filter.correct(measurement(d));
            const float* p=filter.statePost.ptr<float>();
            velocity={p[4],p[5]};
        }
        det=d;
        det.is_predicted=false;
        seen=now;
        last_det_time=now;
        predicted_streak=0;
        auto point=center(d.box);
        if (trail.empty() || trail.back()!=point) trail.push_back(point);
        if (trail.size()>32) trail.pop_front();
    }
    // Advance state by Kalman prediction only (when YOLO is skipped).
    // Does NOT increment hits and explicitly marks detection as predicted.
    Detection advance_predicted(float dt, cv::Size bounds) {
        cv::Rect pred = predict(dt);
        filter.statePre.copyTo(filter.statePost);
        filter.errorCovPre.copyTo(filter.errorCovPost);
        if (bounds.width > 0 && bounds.height > 0) {
            pred &= cv::Rect(0, 0, bounds.width, bounds.height);
        }
        if (pred.width < 2 || pred.height < 2) pred = det.box;
        det.box = pred;
        det.is_predicted = true;
        ++predicted_streak;
        auto point = center(det.box);
        if (trail.empty() || trail.back() != point) trail.push_back(point);
        if (trail.size() > 32) trail.pop_front();
        return det;
    }
};

// Maximum-weight bipartite assignment. Each row also has a zero-weight
// unmatched choice, so impossible edges never force an ID onto a detection.
inline std::vector<int> assign_boxes(const std::vector<std::vector<double>>& score) {
    int n=score.size();
    if (!n) return {};
    int m=score.front().size()+n;
    std::vector<double> u(n+1),v(m+1);
    std::vector<int> p(m+1),way(m+1),result(n,-1);
    for (int i=1;i<=n;++i) {
        p[0]=i;
        int j=0;
        std::vector<double> slack(m+1,1e9);
        std::vector<bool> used(m+1);
        do {
            used[j]=true;
            int row=p[j],next=0;
            double delta=1e9;
            for (int k=1;k<=m;++k) if (!used[k]) {
                double cost=(k<=m-n ? -score[row-1][k-1] : 0.)-u[row]-v[k];
                if (cost<slack[k]) { slack[k]=cost; way[k]=j; }
                if (slack[k]<delta) { delta=slack[k]; next=k; }
            }
            for (int k=0;k<=m;++k) {
                if (used[k]) { u[p[k]]+=delta; v[k]-=delta; }
                else slack[k]-=delta;
            }
            j=next;
        } while (p[j]);
        do {
            int prev=way[j];
            p[j]=p[prev];
            j=prev;
        } while (j);
    }
    for (int j=1;j<=m-n;++j)
        if (p[j] && score[p[j]-1][j-1]>0) result[p[j]-1]=j-1;
    return result;
}

// ByteTrack-style association, with elapsed time instead of a fixed frame rate.
class Tracker {
    int next_=1;
    double last_=0;
    std::map<int,Track> tracks_;
    bool lost_flag_=false;
public:
    const Track& get(int id) const { return tracks_.at(id); }
    bool has(int id) const { return tracks_.count(id) > 0; }
    size_t size() const { return tracks_.size(); }
    void clear() { tracks_.clear(); lost_flag_=false; last_=0; }
    bool consume_lost_flag() { bool v = lost_flag_; lost_flag_ = false; return v; }

    double max_speed() const {
        double ms = 0.0;
        for (const auto& [id, t] : tracks_) {
            if (t.hits >= 3) {
                ms = std::max(ms, static_cast<double>(cv::norm(t.velocity)));
            }
        }
        return ms;
    }

    float min_confidence() const {
        float sum = 0.0f;
        int cnt = 0;
        for (const auto& [id, t] : tracks_) {
            if (t.hits >= 3) {
                sum += t.det.confidence;
                ++cnt;
            }
        }
        return (cnt > 0) ? (sum / static_cast<float>(cnt)) : 1.0f;
    }

    int confirmed_count() const {
        int c = 0;
        for (const auto& [id, t] : tracks_) {
            if (t.hits >= 3) ++c;
        }
        return c;
    }

    double stability_ratio() const {
        if (tracks_.empty()) return 1.0;
        int stable = 0;
        for (const auto& [id, t] : tracks_) {
            if (t.hits >= 3) ++stable;
        }
        return static_cast<double>(stable) / static_cast<double>(tracks_.size());
    }

    bool has_crossing() const {
        std::vector<cv::Rect> rects;
        rects.reserve(tracks_.size());
        for (const auto& [id, t] : tracks_) {
            if (t.hits >= 2) rects.push_back(t.det.box);
        }
        for (size_t i = 0; i < rects.size(); ++i) {
            for (size_t j = i + 1; j < rects.size(); ++j) {
                double inter = (rects[i] & rects[j]).area();
                double uni = rects[i].area() + rects[j].area() - inter;
                if (uni > 0.0 && inter / uni > 0.45) return true;
            }
        }
        return false;
    }

    // Per-frame Kalman prediction step when YOLO inference is skipped.
    // Expires stale tracks beyond max_pred_age_s and signals lost_flag_.
    std::vector<Detection> predict_only(double now, cv::Size bounds, double max_pred_age_s = 0.35) {
        std::vector<Detection> result;
        float dt = static_cast<float>(std::clamp(now - last_, 0.001, 0.5));
        last_ = now;
        for (auto it = tracks_.begin(); it != tracks_.end();) {
            auto& t = it->second;
            if (now - t.last_det_time > max_pred_age_s) {
                if (t.hits >= 3) lost_flag_ = true;
                it = tracks_.erase(it);
                continue;
            }
            if (t.hits >= 1) {
                result.push_back(t.advance_predicted(dt, bounds));
            }
            ++it;
        }
        return result;
    }

    std::vector<Detection> update(double now, std::vector<Detection> boxes, float high,
                                  const cv::Mat& image = {}) {
        std::vector<Appearance> colors;
        for (const auto& box:boxes) colors.push_back(signature(image,box.box));
        std::map<int,cv::Rect> predicted;
        for (auto it=tracks_.begin();it!=tracks_.end();) {
            auto& t=it->second;
            if (now-t.seen>(t.hits<2?.25:.8)) {
                if (t.hits>=3) lost_flag_=true;
                it=tracks_.erase(it);
            } else {
                predicted[t.id]=t.predict(std::clamp(now-last_,.001,.5));
                ++it;
            }
        }
        last_=now;
        std::set<int> matched;
        std::vector<Detection> result;
        for (bool strong:{true,false}) {
            std::vector<int> ids;
            std::vector<Detection*> candidates;
            for (auto& d:boxes)
                if ((d.confidence>=high)==strong) candidates.push_back(&d);
            if (candidates.empty()) continue;
            for (auto& [id,t]:tracks_)
                if (!matched.count(id) && (strong || now-t.seen<.25)) ids.push_back(id);
            // Assign detections to tracks, not the reverse: the number of
            // detections is usually much smaller than the set of lost IDs.
            std::vector<std::vector<double>> scores(candidates.size(),std::vector<double>(ids.size()));
            for (size_t i=0;i<candidates.size();++i) {
                const auto& d=*candidates[i];
                for (size_t j=0;j<ids.size();++j) {
                    const auto& t=get(ids[j]);
                    const auto& color=colors[candidates[i]-boxes.data()];
                    double similar=0;
                    for (size_t k=0;k<color.size();++k)
                        similar+=std::min(color[k],t.appearance[k]);
                    bool same=d.class_id==t.det.class_id;
                    if (!same && similar<.88) continue;
                    auto r=predicted.at(t.id);
                    double overlap=(r & d.box).area();
                    double iou=overlap/std::max(1.,r.area()+d.box.area()-overlap);
                    double scale=std::min(r.area(),d.box.area())/double(std::max(r.area(),d.box.area()));
                    double distance=cv::norm(Track::center(r)-Track::center(d.box));
                    double radius=.5*(r.width+r.height);
                    bool nearby=scale>.55 && now-t.seen<.2 && distance<radius;
                    if ((same && (iou>=(strong?.18:.32) || (strong && nearby))) ||
                        (!same && similar>.88 && (nearby || iou>.45))) {
                        scores[i][j]=(.1+iou+.15*std::max(0.,1.-distance/radius))/
                                     (1.+now-t.seen)+.2*similar;
                    } else if (similar>.72 && now-t.seen<.45 && (strong || same)) {
                        // Compare with the last observation when a sharp turn
                        // makes the constant-velocity prediction unreliable.
                        double gap=now-t.seen;
                        double travel=cv::norm(Track::center(t.det.box)-Track::center(d.box));
                        double bound=.6*std::hypot(t.det.box.width,t.det.box.height)+
                                     gap*std::max(250.,cv::norm(t.velocity)*1.5);
                        if (travel<bound)
                            scores[i][j]=.18*similar*(1.-travel/bound)/(1.+gap);
                    }
                }
            }
            auto assignment=assign_boxes(scores);
            for (size_t i=0;i<candidates.size();++i) {
                if (assignment[i]<0) continue;
                auto& d=*candidates[i];
                d.track_id=ids[assignment[i]];
                matched.insert(d.track_id);
                auto& track=tracks_.at(d.track_id);
                track.remember(d,now);
                track.appearance=colors[candidates[i]-boxes.data()];
                result.push_back(d);
            }
        }
        for (auto& d:boxes) {
            if (d.track_id || d.confidence<high) continue;
            d.track_id=next_++;
            auto track=tracks_.try_emplace(d.track_id,d.track_id,d,now).first;
            track->second.appearance=colors[&d-boxes.data()];
            result.push_back(d);
        }
        return result;
    }
};
