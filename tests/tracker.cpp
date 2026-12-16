#include "tracker.h"
#include <cassert>
#include <iostream>

Detection make_box(int x, float score=.8, int cls=0) {
    return {cls, "test", score, {x,10,36,30}};
}

int main() {
    // Greedy assignment would lose the second target.
    assert((assign_boxes({{.9,.8},{.82,0}})==std::vector<int>{1,0}));
    assert((assign_boxes({{0},{.2}})==std::vector<int>{-1,0}));
    assert(assign_boxes({}).empty());
    Tracker tracker;
    assert(tracker.update(0,{make_box(1,.2)},.35).empty());
    auto first=tracker.update(.02,{make_box(1),make_box(140)},.35);
    assert(first.size()==2 && first[0].track_id!=first[1].track_id);
    for (int i=1;i<=28;++i) {
        auto a=make_box(1+4*i,i==8?.15:.9);
        auto b=make_box(140-4*i);
        auto pair=tracker.update(.02+.02*i,{b,a},.35);
        assert(pair.size()==2);
        for (const auto& d:pair)
            assert(d.track_id==(d.box.x==a.box.x ? first[0].track_id : first[1].track_id));
    }
    assert(tracker.get(first[0].track_id).velocity.x>0);
    assert(tracker.get(first[1].track_id).velocity.x<0);
    assert(tracker.update(.60,{},.35).empty());
    auto recovered=tracker.update(.62,{make_box(121)},.35);
    assert(recovered[0].track_id==first[0].track_id);
    auto changed=tracker.update(.64,{make_box(125,.9,1)},.35);
    assert(changed[0].track_id!=first[0].track_id);
    auto expired=tracker.update(1.6,{make_box(121)},.35);
    assert(expired[0].track_id!=first[0].track_id);
    Tracker chroma;
    cv::Mat yellow(80,140,CV_8UC3,cv::Scalar(20,210,240));
    int id=chroma.update(0,{make_box(1)},.35,yellow)[0].track_id;
    assert(chroma.update(.02,{make_box(8,.8,1)},.35,yellow)[0].track_id==id);
    assert(chroma.update(.22,{make_box(70,.8,1)},.35,yellow)[0].track_id==id);
    cv::Mat blue(80,140,CV_8UC3,cv::Scalar(240,30,20));
    assert(chroma.update(.24,{make_box(71,.8,0)},.35,blue)[0].track_id!=id);
    std::cout<<"Tracker OK\n";
}
