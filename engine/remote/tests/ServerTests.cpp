#include "ember/remote/Server.h"

#include <doctest/doctest.h>

#include <winsock2.h>
#include <ws2tcpip.h>

#include <chrono>
#include <string>
#include <thread>

using namespace ember;
using namespace ember::remote;

namespace {

// A blocking client. Empty string from readLine(): the server closed the connection (or 5 s passed).
struct TestClient {
    SOCKET socket = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    std::string buffer;

    explicit TestClient(u16 port)
    {
        const DWORD timeout = 5000;
        setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(port);
        REQUIRE(connect(socket, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
    }
    ~TestClient() { closesocket(socket); }

    void write(const std::string& text) { send(socket, text.data(), static_cast<int>(text.size()), 0); }
    std::string readLine()
    {
        while (buffer.find('\n') == std::string::npos) {
            char chunk[4096];
            const int count = recv(socket, chunk, sizeof(chunk), 0);
            if (count <= 0) {
                return {};
            }
            buffer.append(chunk, static_cast<usize>(count));
        }
        const usize end = buffer.find('\n');
        std::string line = buffer.substr(0, end);
        buffer.erase(0, end + 1);
        return line;
    }
};

std::vector<Request> waitForRequests(Server& server, usize count)
{
    std::vector<Request> all;
    for (int i = 0; i < 500 && all.size() < count; ++i) {
        for (Request& r : server.takeRequests()) {
            all.push_back(std::move(r));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return all;
}

} // namespace

TEST_CASE("requests arrive in order and answers go back to the client that asked")
{
    const auto server = Server::start(0);
    REQUIRE(server);
    TestClient a(server->port());
    TestClient b(server->port());

    // Two requests in one packet, and one split over two.
    a.write("{\"id\":1,\"method\":\"one\"}\n{\"id\":\"x\",\"method\":\"two\",\"params\":{\"n\":5}}\n");
    std::vector<Request> requests = waitForRequests(*server, 2);
    REQUIRE(requests.size() == 2);
    CHECK(requests[0].method == "one");
    CHECK(requests[0].params.is_object());
    CHECK(requests[1].params["n"] == 5);
    b.write("{\"id\":7,\"met");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    b.write("hod\":\"three\"}\n");
    std::vector<Request> more = waitForRequests(*server, 1);
    REQUIRE(more.size() == 1);

    server->respond(more[0], {{"ok", true}});
    server->fail(requests[1], "no");
    server->respond(requests[0], "done");
    CHECK(Json::parse(b.readLine()) == Json{{"id", 7}, {"result", {{"ok", true}}}});
    CHECK(Json::parse(a.readLine()) == Json{{"id", "x"}, {"error", "no"}});
    CHECK(Json::parse(a.readLine()) == Json{{"id", 1}, {"result", "done"}});
}

TEST_CASE("an HTTP request, as a web page could send, is cut off before its body")
{
    const auto server = Server::start(0);
    REQUIRE(server);
    TestClient client(server->port());
    client.write("POST / HTTP/1.1\r\nHost: localhost\r\n\r\n{\"id\":1,\"method\":\"delete_entity\"}\n");
    CHECK(Json::parse(client.readLine())["error"].is_string());
    CHECK(client.readLine().empty()); // closed
    CHECK(server->takeRequests().empty());
}

TEST_CASE("bad params are an error, and answering a client that left is harmless")
{
    const auto server = Server::start(0);
    REQUIRE(server);
    Request orphan;
    {
        TestClient client(server->port());
        client.write("{\"id\":1,\"method\":\"m\",\"params\":[]}\n{\"id\":2,\"method\":\"m\"}\n");
        CHECK(Json::parse(client.readLine())["id"] == 1);
        std::vector<Request> requests = waitForRequests(*server, 1);
        REQUIRE(requests.size() == 1);
        orphan = requests[0];
    }
    server->respond(orphan, Json::object());
    TestClient next(server->port());
    next.write("{\"method\":\"still alive\"}\n");
    CHECK(waitForRequests(*server, 1).size() == 1);
}

TEST_CASE("a port can't be opened twice")
{
    const auto server = Server::start(0);
    REQUIRE(server);
    CHECK(Server::start(server->port()) == nullptr);
}
