#include "ember/core/Log.h"

#include <doctest/doctest.h>

using namespace ember;

TEST_CASE("the log keeps its last messages, numbered")
{
    EMBER_LOG_INFO("first");
    const u64 first = logHistory().back().number;
    EMBER_LOG_WARN("second {}", 2);
    const std::vector<LogEntry> after = logHistory(first);
    REQUIRE(after.size() == 1);
    CHECK(after[0].number == first + 1);
    CHECK(after[0].level == LogLevel::Warn);
    CHECK(after[0].text.ends_with("second 2"));

    for (usize i = 0; i < kLogHistory; ++i) {
        EMBER_LOG_TRACE("fill");
    }
    const std::vector<LogEntry> all = logHistory();
    CHECK(all.size() == kLogHistory);
    CHECK(all.front().number == first + 2); // the oldest ones made room
}
