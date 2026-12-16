#include "trigger_gate.h"
#include <cassert>

int main() {
    TriggerGate gate;
    cv::Mat still(100, 100, CV_8U, cv::Scalar(50));
    cv::Mat moving = still.clone(), outside = still.clone();
    moving(cv::Rect(5, 5, 20, 20)).setTo(200);
    outside(cv::Rect(60, 60, 20, 20)).setTo(200);
    const std::vector<Detection> person{{0, "person", 0.9f, {0, 0, 50, 50}}};
    assert(!gate.update(0, 0, 2, 3, still, person, {}));
    assert(!gate.update(.1, 3, 2, 3, still, person, {})); // static
    assert(!gate.update(.2, 90, 2, 3, still + 50, person, {})); // lights on
    assert(!gate.update(.3, 90, 2, 3, still, person, {})); // lights off
    assert(!gate.update(.4, 4, 2, 3, outside, person, {}));
    assert(!gate.update(.5, 4, 2, 3, moving, {}, {}));
    assert(!gate.update(.6, 4, 2, 3, still, person, {"car"}));
    assert(!gate.update(.7, 1, 2, 3, moving, person, {}));
    assert(gate.update(1, 2, 2, 3, still, person, {"person"}));
    assert(!gate.update(2.5, 4, 2, 3, moving, person, {})); // cooldown
    assert(!gate.update(3.5, 0, 2, 3, moving, person, {}));
    assert(gate.update(4, 4, 2, 3, still, person, {}));
    for (int i = 1; i <= 40; ++i)
        assert(!gate.update(4 + 0.1*i, 4, 2, 3, i%2 ? moving : still, person, {}));
    assert(gate.update(9.1, 4, 2, 3, moving, person, {}));

    TriggerGate multi;
    std::vector<Detection> people=person;
    people[0].track_id=11;
    people.push_back({0,"person",.8f,{50,50,50,50},12});
    cv::Mat both;
    cv::max(moving,outside,both);
    assert(!multi.update(0,0,2,3,still,people,{}));
    assert(multi.update(.1,8,2,3,both,people,{}));
    assert((multi.ids==std::vector<int>{11,12}));
    for (int i=1;i<=32;++i)
        assert(!multi.update(.1+.1*i,8,2,3,i%2?still:both,people,{}));
    people[1].track_id=13;
    assert(multi.update(3.4,8,2,3,still,people,{}));
    assert((multi.ids==std::vector<int>{13}));
    people[0].confidence=.15;
    assert(!multi.update(8,4,2,3,moving,people,{},.35));

    TriggerGate feedback;
    auto small=still.clone();
    small(cv::Rect(5,5,8,8)).setTo(150);  // 2.56% of the detection
    feedback.update(0,0,2,3,still,person,{});
    assert(!feedback.update(.1,4,2,3,small,person,{},.35,{.15,.15,.2,.2}));
    assert(feedback.update(.2,4,2,3,still,person,{},.35,{.7,.7,.2,.2}));
}
