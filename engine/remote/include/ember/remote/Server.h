#pragma once

// A control port for tools on the same machine (such as the MCP server in tools/mcp). It only moves
// messages; what the methods do is up to whoever calls takeRequests() (the runtime's RemoteControl).
//
// Protocol: one JSON object per line over TCP, on 127.0.0.1 only.
//   -> {"id": 1, "method": "get_entity", "params": {"id": "..."}}
//   <- {"id": 1, "result": {...}}   or   {"id": 1, "error": "what went wrong"}
//
// There is no password: any program running on this machine can connect, so only open the port when
// asked to. Web pages can't use it: the first line that isn't a request (such as an HTTP header)
// closes the connection.

#include "ember/core/Serialize.h"
#include "ember/core/Types.h"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ember::remote {

struct Request {
    u64 client = 0;
    Json id; // the caller's, sent back with the answer
    std::string method;
    Json params; // always an object
};

// Sockets live on a thread of their own. Requests wait until the main thread takes them, so
// handling one never races with the frame.
class Server {
public:
    // port 0: any free one. Null (and a log) on failure.
    static std::unique_ptr<Server> start(u16 port);
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    u16 port() const;
    u32 clientCount() const;

    // In the order they arrived. Answer each one, now or in a later frame.
    std::vector<Request> takeRequests();
    void respond(const Request& request, Json result);
    void fail(const Request& request, std::string_view error);

private:
    struct Impl;
    explicit Server(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> m_impl;
};

} // namespace ember::remote
