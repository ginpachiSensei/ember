#include "ember/core/Log.h"

#include <chrono>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace ember {

namespace {

std::mutex g_logMutex;
std::deque<LogEntry> g_history; // guarded by g_logMutex
u64 g_lastNumber = 0;
const auto g_startTime = std::chrono::steady_clock::now();

const char* levelName(LogLevel level)
{
    switch (level) {
    case LogLevel::Trace: return "trace";
    case LogLevel::Info: return "info ";
    case LogLevel::Warn: return "warn ";
    case LogLevel::Error: return "error";
    case LogLevel::Fatal: return "FATAL";
    }
    return "?????";
}

} // namespace

void logMessage(LogLevel level, std::string_view message)
{
    const f64 seconds = std::chrono::duration<f64>(std::chrono::steady_clock::now() - g_startTime).count();
    const std::string line = std::format("[{:9.3f}] [{}] {}\n", seconds, levelName(level), message);

    std::lock_guard lock(g_logMutex);
    g_history.push_back({++g_lastNumber, level, line.substr(0, line.size() - 1)});
    if (g_history.size() > kLogHistory) {
        g_history.pop_front();
    }
    std::FILE* out = level >= LogLevel::Warn ? stderr : stdout;
    std::fputs(line.c_str(), out);
    std::fflush(out);
#if defined(_WIN32)
    OutputDebugStringA(line.c_str());
#endif
}

std::vector<LogEntry> logHistory(u64 after)
{
    std::lock_guard lock(g_logMutex);
    std::vector<LogEntry> entries;
    for (const LogEntry& entry : g_history) {
        if (entry.number > after) {
            entries.push_back(entry);
        }
    }
    return entries;
}

} // namespace ember
