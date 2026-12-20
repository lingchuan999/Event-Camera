// Phase 5.1-A3 / C922 sequence policy tests (pure C++, no camera or OpenCV).
#include "frame_seq.h"
#include <cassert>
#include <cstdio>

int main() {
    // 1. All-zero sequence is never a new frame.
    {
        FrameSequenceGate g(1.5);
        assert(!g.accept(0, 0.0));
        assert(!g.online());
        assert(g.valid_frames() == 0);
        assert(g.invalid() == 1);
        assert(!g.accept(0, 0.1));
        assert(g.valid_frames() == 0);
    }

    // 2. Sequence advances; gaps are legal and each accepted seq is a new frame.
    {
        FrameSequenceGate g(1.5);
        assert(g.accept(1, 0.0));
        assert(g.online());
        assert(g.accept(2, 0.033));
        assert(g.accept(7, 0.100)); // 3..6 skipped by the source, still new
        assert(g.valid_frames() == 3);
        assert(g.last_seq() == 7);
        assert(g.duplicates() == 0);
    }

    // 3. Duplicate / old sequence is rejected even if frames keep arriving.
    {
        FrameSequenceGate g(1.5);
        assert(g.accept(10, 0.0));
        assert(!g.accept(10, 0.033));
        assert(!g.accept(9, 0.066));
        assert(g.valid_frames() == 1);
        assert(g.duplicates() == 2);
        assert(g.online());
    }

    // 4. Static scene, new source sequence: the camera delivered a new frame.
    {
        FrameSequenceGate g(1.5);
        for (uint64_t s = 1; s <= 5; ++s) {
            assert(g.accept(s, s * 0.033));
        }
        assert(g.valid_frames() == 5);
        assert(g.duplicates() == 0);
    }

    // 5. Source stops: no new frames, offline after the freeze timeout, and the
    //    last valid frame is never counted twice.
    {
        FrameSequenceGate g(1.5);
        assert(g.accept(100, 1.0));
        g.tick(1.4);
        assert(g.online());
        g.tick(2.4);
        assert(g.online()); // 1.4 s <= 1.5 s
        g.tick(2.6);
        assert(!g.online()); // 1.6 s > 1.5 s
        assert(!g.accept(100, 2.7)); // re-sent old frame does not restore online
        assert(!g.online());
        assert(g.valid_frames() == 1);
    }

    // 6. Recovery: the first genuinely new sequence brings the source online.
    {
        FrameSequenceGate g(1.5);
        assert(g.accept(100, 1.0));
        g.tick(3.0);
        assert(!g.online());
        assert(g.accept(101, 3.1));
        assert(g.online());
        assert(g.recovered_on_last_accept());
        assert(g.valid_frames() == 2);
        assert(g.recoveries() == 1);
    }

    // 7. USB physical disconnect: attempts and successes are counted separately,
    //    nothing is online until a new sequence arrives.
    {
        FrameSequenceGate g(1.5);
        assert(g.accept(5, 0.0));
        g.mark_offline();
        assert(!g.online());
        g.note_reconnect_attempt();
        g.note_reconnect_attempt();
        assert(!g.online());
        assert(g.reconnect_attempts() == 2);
        assert(g.reconnect_successes() == 0);
        g.note_reconnect_success();
        assert(!g.online()); // device reopened, but no new frame yet
        assert(!g.accept(5, 1.0)); // stale buffer frame is not new
        assert(!g.online());
        assert(g.accept(6, 1.1));
        assert(g.online());
        assert(g.recoveries() == 1);
        assert(g.reconnect_successes() == 1);
        assert(g.valid_frames() == 2);
    }

    // 8. Uptime before any first frame is not "online".
    {
        FrameSequenceGate g(1.5);
        g.tick(10.0);
        assert(!g.online());
        assert(g.valid_frames() == 0);
    }

    std::printf("frame_seq tests: PASS\n");
    return 0;
}
