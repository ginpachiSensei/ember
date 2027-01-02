#pragma once

#include "ember/core/Types.h"

#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ember {

enum class LogLevel : u8 { Trace, Info, Warn, Error, Fatal };

// Thread-safe. Writes to stdout/stderr and, on Windows, the debugger output window.
void logMessage(LogLevel level, std::string_view message);

// The last kLogHistory messages are kept, so tools can read them without access to the console.
inline constexpr usize kLogHistory = 1000;

struct LogEntry {
    u64 number = 0; // counts up from 1
    LogLevel level = LogLevel::Info;
    std::string text; // the whole line, as printed, without the line break
};

std::vector<LogEntry> logHistory(u64 after = 0); // messages with a higher number, oldest first. Thread-safe.

template <typename... Args>
void log(LogLevel level, std::format_string<Args...> fmt, Args&&... args)
{
    logMessage(level, std::format(fmt, std::forward<Args>(args)...));
}

} // namespace ember

#define EMBER_LOG_TRACE(...) ::ember::log(::ember::LogLevel::Trace, __VA_ARGS__)
#define EMBER_LOG_INFO(...) ::ember::log(::ember::LogLevel::Info, __VA_ARGS__)
#define EMBER_LOG_WARN(...) ::ember::log(::ember::LogLevel::Warn, __VA_ARGS__)
#define EMBER_LOG_ERROR(...) ::ember::log(::ember::LogLevel::Error, __VA_ARGS__)
#define EMBER_LOG_FATAL(...) ::ember::log(::ember::LogLevel::Fatal, __VA_ARGS__)
