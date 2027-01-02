#include "ember/remote/Server.h"

#include "ember/core/Log.h"

#include <winsock2.h>
#include <ws2tcpip.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>
#include <utility>

namespace ember::remote {

namespace {

constexpr usize kMaxClients = 8;
constexpr usize kMaxLine = 1 << 20;       // a longer request closes the connection
constexpr usize kMaxUnsent = 64 << 20;    // so does not reading the answers

struct Client {
    u64 id = 0;
    SOCKET socket = INVALID_SOCKET;
    std::string in;
    std::string out;
    bool closing = false; // close once `out` is sent
    bool dead = false;
};

std::string toLine(const Json& json)
{
    // Names can come from files with broken UTF-8; replace it instead of throwing.
    return json.dump(-1, ' ', false, Json::error_handler_t::replace) + "\n";
}

} // namespace

struct Server::Impl {
    SOCKET listener = INVALID_SOCKET;
    u16 port = 0;
    std::thread thread;
    std::atomic<bool> stop = false;
    std::atomic<u32> clientCount = 0;
    std::atomic<u32> unanswered = 0;

    std::mutex mutex; // guards the two queues
    std::vector<Request> requests;
    std::vector<std::pair<u64, std::string>> answers; // client id, line

    // The thread's own.
    std::vector<Client> clients;
    u64 nextClient = 1;

    void run();
    void acceptClient();
    void receive(Client& client);
    void handleLine(Client& client, std::string_view line);
    void answer(const Request& request, Json message);
};

std::unique_ptr<Server> Server::start(u16 port)
{
    WSADATA data;
    if (WSAStartup(MAKEWORD(2, 2), &data) != 0) {
        EMBER_LOG_ERROR("Remote control: no sockets");
        return nullptr;
    }
    auto impl = std::make_unique<Impl>();
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(port);
    int size = sizeof(address);
    const BOOL exclusive = TRUE; // nobody else may take over the port
    u_long nonBlocking = 1;
    impl->listener = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (impl->listener == INVALID_SOCKET ||
        setsockopt(impl->listener, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&exclusive),
                   sizeof(exclusive)) != 0 ||
        bind(impl->listener, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0 ||
        listen(impl->listener, SOMAXCONN) != 0 || ioctlsocket(impl->listener, FIONBIO, &nonBlocking) != 0 ||
        getsockname(impl->listener, reinterpret_cast<sockaddr*>(&address), &size) != 0) {
        EMBER_LOG_ERROR("Remote control: can't listen on port {} (error {})", port, WSAGetLastError());
        if (impl->listener != INVALID_SOCKET) {
            closesocket(impl->listener);
        }
        WSACleanup();
        return nullptr;
    }
    impl->port = ntohs(address.sin_port);
    impl->thread = std::thread([raw = impl.get()] { raw->run(); });
    return std::unique_ptr<Server>(new Server(std::move(impl)));
}

Server::Server(std::unique_ptr<Impl> impl) : m_impl(std::move(impl)) {}

Server::~Server()
{
    m_impl->stop = true;
    m_impl->thread.join();
    WSACleanup();
}

u16 Server::port() const
{
    return m_impl->port;
}

u32 Server::clientCount() const
{
    return m_impl->clientCount;
}

std::vector<Request> Server::takeRequests()
{
    std::lock_guard lock(m_impl->mutex);
    return std::exchange(m_impl->requests, {});
}

void Server::respond(const Request& request, Json result)
{
    m_impl->answer(request, Json{{"id", request.id}, {"result", std::move(result)}});
}

void Server::fail(const Request& request, std::string_view error)
{
    m_impl->answer(request, Json{{"id", request.id}, {"error", std::string(error)}});
}

void Server::Impl::answer(const Request& request, Json message)
{
    std::string line = toLine(message);
    std::lock_guard lock(mutex);
    answers.emplace_back(request.client, std::move(line));
}

void Server::Impl::run()
{
    while (!stop) {
        {
            std::lock_guard lock(mutex);
            for (auto& [id, line] : answers) {
                --unanswered;
                const auto it = std::find_if(clients.begin(), clients.end(), [&](const Client& c) { return c.id == id; });
                if (it != clients.end()) { // otherwise it hung up before the answer
                    it->out += line;
                    it->dead = it->dead || it->out.size() > kMaxUnsent;
                }
            }
            answers.clear();
        }

        fd_set readable;
        fd_set writable;
        FD_ZERO(&readable);
        FD_ZERO(&writable);
        FD_SET(listener, &readable);
        for (const Client& client : clients) {
            FD_SET(client.socket, &readable);
            if (!client.out.empty()) {
                FD_SET(client.socket, &writable);
            }
        }
        // Answers don't wake select(), so look for them often, but only while some are due.
        timeval timeout{0, unanswered > 0 ? 2'000 : 50'000};
        if (select(0, &readable, &writable, nullptr, &timeout) == SOCKET_ERROR) {
            EMBER_LOG_ERROR("Remote control stopped (error {})", WSAGetLastError());
            break;
        }

        for (Client& client : clients) {
            if (FD_ISSET(client.socket, &readable)) {
                receive(client);
            }
            if (!client.dead && !client.out.empty()) {
                const int count = static_cast<int>(std::min<usize>(client.out.size(), 1 << 20));
                const int sent = send(client.socket, client.out.data(), count, 0);
                if (sent > 0) {
                    client.out.erase(0, static_cast<usize>(sent));
                } else if (WSAGetLastError() != WSAEWOULDBLOCK) {
                    client.dead = true;
                }
            }
            if (client.dead || (client.closing && client.out.empty())) {
                client.dead = true;
                closesocket(client.socket);
            }
        }
        std::erase_if(clients, [](const Client& client) { return client.dead; });
        if (FD_ISSET(listener, &readable)) {
            acceptClient();
        }
        clientCount = static_cast<u32>(clients.size());
    }
    for (Client& client : clients) {
        closesocket(client.socket);
    }
    closesocket(listener);
    clientCount = 0;
}

void Server::Impl::acceptClient()
{
    const SOCKET socket = accept(listener, nullptr, nullptr);
    if (socket == INVALID_SOCKET) {
        return;
    }
    u_long nonBlocking = 1;
    if (clients.size() >= kMaxClients || ioctlsocket(socket, FIONBIO, &nonBlocking) != 0) {
        closesocket(socket);
        return;
    }
    Client client;
    client.id = nextClient++;
    client.socket = socket;
    clients.push_back(std::move(client));
}

void Server::Impl::receive(Client& client)
{
    char buffer[16 * 1024];
    const int count = recv(client.socket, buffer, sizeof(buffer), 0);
    if (count <= 0) {
        client.dead = count == 0 || WSAGetLastError() != WSAEWOULDBLOCK;
        return;
    }
    if (client.closing) {
        return; // it already sent garbage: ignore the rest
    }
    client.in.append(buffer, static_cast<usize>(count));
    usize start = 0;
    for (usize end = client.in.find('\n'); end != std::string::npos && !client.closing; end = client.in.find('\n', start)) {
        handleLine(client, std::string_view(client.in).substr(start, end - start));
        start = end + 1;
    }
    client.in.erase(0, start);
    if (client.in.size() > kMaxLine) {
        client.dead = true;
    }
}

void Server::Impl::handleLine(Client& client, std::string_view line)
{
    Json json = Json::parse(line, nullptr, /*allow_exceptions=*/false);
    const auto method = json.is_object() ? json.find("method") : json.end();
    if (!json.is_object() || method == json.end() || !method->is_string()) {
        client.out += toLine(Json{{"id", nullptr}, {"error", "Not a request: expected {\"id\", \"method\", \"params\"}"}});
        client.closing = true;
        return;
    }
    Request request;
    request.client = client.id;
    request.method = method->get<std::string>();
    request.id = json.value("id", Json());
    request.params = json.value("params", Json::object());
    if (!request.params.is_object()) {
        client.out += toLine(Json{{"id", request.id}, {"error", "params must be an object"}});
        return;
    }
    ++unanswered;
    std::lock_guard lock(mutex);
    requests.push_back(std::move(request));
}

} // namespace ember::remote
