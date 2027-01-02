#include "ember/asset/AssetManager.h"

#include "ember/asset/Cooked.h"
#include "ember/core/Log.h"
#include "ember/core/Profile.h"

#include <cstdlib>
#include <format>
#include <fstream>
#include <iterator>

namespace ember::asset {

namespace fs = std::filesystem;

namespace {

fs::file_time_type writeTime(const fs::path& path)
{
    std::error_code ec;
    const auto time = fs::last_write_time(path, ec);
    return ec ? fs::file_time_type{} : time;
}

bool sameContents(const fs::path& a, const fs::path& b)
{
    std::error_code ec;
    if (fs::file_size(a, ec) != fs::file_size(b, ec) || ec) {
        return false;
    }
    std::ifstream fa(a, std::ios::binary);
    std::ifstream fb(b, std::ios::binary);
    return std::equal(std::istreambuf_iterator<char>(fa), std::istreambuf_iterator<char>(),
                      std::istreambuf_iterator<char>(fb));
}

// "My Model (1).glb" -> "My_Model_1": a folder name that needs no quoting anywhere.
std::string folderName(const fs::path& file)
{
    std::string name;
    for (const char c : file.stem().string()) {
        const bool plain = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
        if (plain) {
            name += c;
        } else if (!name.empty() && name.back() != '_') {
            name += '_';
        }
    }
    while (!name.empty() && name.back() == '_') {
        name.pop_back();
    }
    return name.empty() ? "Model" : name;
}

} // namespace

const char* assetStateName(AssetState state)
{
    switch (state) {
    case AssetState::Unloaded: return "Unloaded";
    case AssetState::Loading: return "Loading";
    case AssetState::Ready: return "Ready";
    case AssetState::Failed: return "Failed";
    }
    return "?";
}

AssetManager::AssetManager(const AssetManagerDesc& desc, JobSystem& jobs)
    : m_desc(desc)
    , m_jobs(jobs)
    , m_manifest(Manifest::load(desc.cookedDir))
{
    EMBER_LOG_INFO("Asset manifest: {} assets in {}", m_manifest.entries.size(), desc.cookedDir.string());
}

AssetManager::~AssetManager()
{
    m_jobs.wait(m_importsInFlight);
    m_jobs.wait(m_inFlight);
    for (LoadJob* job : m_finished) {
        delete job;
    }
}

Guid AssetManager::findBySource(std::string_view source) const
{
    const ManifestEntry* entry = m_manifest.findBySource(source);
    return entry ? entry->guid : Guid{};
}

void AssetManager::acquire(const Guid& guid)
{
    Record& record = m_records[guid];
    if (record.refs++ == 0 && record.state == AssetState::Unloaded) {
        startLoad(guid);
    }
}

void AssetManager::release(const Guid& guid)
{
    const auto it = m_records.find(guid);
    if (it == m_records.end() || it->second.refs == 0) {
        return;
    }
    Record& record = it->second;
    if (--record.refs == 0 && record.state != AssetState::Loading) {
        record.model.reset();
        record.environment.reset();
        record.state = AssetState::Unloaded;
    }
}

AssetState AssetManager::state(const Guid& guid) const
{
    const auto it = m_records.find(guid);
    return it == m_records.end() ? AssetState::Unloaded : it->second.state;
}

u32 AssetManager::version(const Guid& guid) const
{
    const auto it = m_records.find(guid);
    return it == m_records.end() ? 0 : it->second.version;
}

const Model* AssetManager::model(const Guid& guid) const
{
    const auto it = m_records.find(guid);
    return it == m_records.end() ? nullptr : it->second.model.get();
}

const HdrImage* AssetManager::environment(const Guid& guid) const
{
    const auto it = m_records.find(guid);
    return it == m_records.end() ? nullptr : it->second.environment.get();
}

void AssetManager::startLoad(const Guid& guid)
{
    Record& record = m_records[guid];
    const ManifestEntry* entry = m_manifest.find(guid);
    if (!entry) {
        EMBER_LOG_ERROR("Asset {} is not in the manifest (run the cooker?)", guid.toString());
        record.state = AssetState::Failed;
        return;
    }
    record.state = AssetState::Loading;
    record.sourceTime = writeTime(m_desc.contentDir / entry->source);

    auto* job = new LoadJob{guid, entry->type, m_desc.cookedDir / entry->cooked};
    m_jobs.run(
        [this, job] {
            EMBER_PROFILE_SCOPE("Load asset");
            const auto start = std::chrono::steady_clock::now();
            if (job->type == AssetType::Model) {
                if (std::optional<Model> model = readCookedModel(job->path)) {
                    job->model = std::make_unique<Model>(std::move(*model));
                }
            } else if (job->type == AssetType::Environment) {
                if (std::optional<HdrImage> env = readCookedEnvironment(job->path)) {
                    job->environment = std::make_unique<HdrImage>(std::move(*env));
                }
            }
            job->ok = job->model || job->environment;
            job->milliseconds = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - start).count();
            std::lock_guard lock(m_finishedMutex);
            m_finished.push_back(job);
        },
        &m_inFlight);
}

void AssetManager::update()
{
    EMBER_PROFILE_FUNCTION();
    std::vector<LoadJob*> finished;
    {
        std::lock_guard lock(m_finishedMutex);
        finished.swap(m_finished);
    }
    for (LoadJob* job : finished) {
        Record& record = m_records[job->guid];
        if (record.refs == 0) {
            record.state = AssetState::Unloaded; // released while loading: drop it
        } else if (job->ok) {
            record.model = std::move(job->model);
            record.environment = std::move(job->environment);
            record.state = AssetState::Ready;
            ++record.version;
            const ManifestEntry* entry = m_manifest.find(job->guid);
            EMBER_LOG_INFO("Loaded {} in {:.1f} ms (worker thread)", entry ? entry->source : job->guid.toString(),
                           job->milliseconds);
        } else {
            // Keep whatever was loaded before (a broken re-cook shouldn't make the asset disappear).
            record.state = record.model || record.environment ? AssetState::Ready : AssetState::Failed;
        }
        delete job;
    }

    // Finished imports: their cooker runs updated the manifest on disk.
    std::vector<ImportResult> imports;
    {
        std::lock_guard lock(m_importsMutex);
        imports.swap(m_finishedImports);
    }
    if (!imports.empty()) {
        m_manifest = Manifest::load(m_desc.cookedDir);
        for (ImportResult& result : imports) {
            if (result.error.empty()) {
                result.guid = findBySource(result.source);
                if (!result.guid.isValid()) {
                    result.error = "the cooker didn't add it to the manifest";
                }
            }
            if (result.error.empty()) {
                EMBER_LOG_INFO("Imported {} as {}", result.file.string(), result.source);
            } else {
                EMBER_LOG_ERROR("Import of {} failed: {}", result.file.string(), result.error);
            }
            m_imports.push_back(std::move(result));
        }
    }

    if (!m_desc.cookerExe.empty()) {
        const auto now = std::chrono::steady_clock::now();
        if (now - m_lastPoll > std::chrono::milliseconds(500)) {
            m_lastPoll = now;
            pollSourceChanges();
        }
    }
}

void AssetManager::pollSourceChanges()
{
    for (auto& [guid, record] : m_records) {
        if (record.refs == 0 || record.state == AssetState::Loading) {
            continue;
        }
        const ManifestEntry* entry = m_manifest.find(guid);
        if (!entry) {
            continue;
        }
        const auto time = writeTime(m_desc.contentDir / entry->source);
        if (time != record.sourceTime) {
            EMBER_LOG_INFO("{} changed, re-cooking", entry->source);
            record.sourceTime = time;
            reload(guid);
        }
    }
}

int AssetManager::runCookerProcess(const std::string& source)
{
    // Development only: a blocking call to the cooker for one file. The cooker skips it if unchanged.
    const std::string command = std::format(R"(""{}" --content "{}" --out "{}" --file "{}"")", m_desc.cookerExe.string(),
                                            m_desc.contentDir.string(), m_desc.cookedDir.string(), source);
    std::lock_guard lock(m_cookerMutex);
    return std::system(command.c_str());
}

bool AssetManager::runCooker(const std::string& source)
{
    const int result = runCookerProcess(source);
    if (result != 0) {
        EMBER_LOG_ERROR("Cooker failed for {} (exit code {})", source, result);
        return false;
    }
    m_manifest = Manifest::load(m_desc.cookedDir);
    return true;
}

bool AssetManager::importFile(const fs::path& file, u32 owner)
{
    if (m_desc.cookerExe.empty()) {
        EMBER_LOG_ERROR("Can't import {}: importing needs the cooker (development builds)", file.string());
        return false;
    }
    if (assetTypeForPath(file) != AssetType::Model) {
        EMBER_LOG_ERROR("Can't import {}: only glTF models (.glb, .gltf) can be imported", file.string());
        return false;
    }
    EMBER_LOG_INFO("Importing {}", file.string());
    // Jobs capture only plain values, so the path travels on the heap (like LoadJob).
    auto* path = new fs::path(file);
    m_jobs.run(
        [this, path, owner] {
            EMBER_PROFILE_SCOPE("Import asset");
            ImportResult result = importOnWorker(*path);
            result.owner = owner;
            delete path;
            std::lock_guard lock(m_importsMutex);
            m_finishedImports.push_back(std::move(result));
        },
        &m_importsInFlight);
    return true;
}

std::vector<ImportResult> AssetManager::takeImports(u32 owner)
{
    std::vector<ImportResult> mine;
    std::erase_if(m_imports, [&](ImportResult& result) {
        if (result.owner != owner) {
            return false;
        }
        mine.push_back(std::move(result));
        return true;
    });
    return mine;
}

// Worker thread: touches only the file system and the cooker, never the manifest in memory.
ImportResult AssetManager::importOnWorker(const fs::path& file)
{
    ImportResult result;
    result.file = file;
    std::error_code ec;
    const fs::path source = fs::weakly_canonical(file, ec);
    if (ec || !fs::is_regular_file(source)) {
        result.error = "file not found";
        return result;
    }
    const fs::path content = fs::weakly_canonical(m_desc.contentDir, ec);

    // Already in the content directory: just cook it where it is.
    const fs::path inside = source.lexically_relative(content);
    if (!inside.empty() && *inside.begin() != "..") {
        result.source = inside.generic_string();
    } else {
        std::optional<std::vector<fs::path>> dependencies = gltfExternalFiles(source);
        if (!dependencies) {
            result.error = "not a valid glTF file";
            return result;
        }
        // content/models/<name>/, or <name>_2, _3, ... if that holds a different model by the same name.
        const std::string name = folderName(source);
        fs::path folder;
        for (u32 n = 1;; ++n) {
            const fs::path candidate = content / "models" / (n == 1 ? name : std::format("{}_{}", name, n));
            const fs::path existing = candidate / source.filename();
            if (!fs::exists(candidate) || (fs::exists(existing) && sameContents(existing, source))) {
                folder = candidate;
                break;
            }
        }
        fs::create_directories(folder, ec);
        std::vector<fs::path> files{source.filename()};
        files.insert(files.end(), dependencies->begin(), dependencies->end());
        for (const fs::path& relative : files) {
            const fs::path from = source.parent_path() / relative;
            const fs::path to = folder / relative;
            if (fs::exists(to) && sameContents(from, to)) {
                continue; // the same model imported again
            }
            fs::create_directories(to.parent_path(), ec);
            if (!fs::copy_file(from, to, fs::copy_options::overwrite_existing, ec)) {
                result.error = std::format("could not copy {}: {}", from.string(), ec.message());
                return result;
            }
        }
        result.source = (folder / source.filename()).lexically_relative(content).generic_string();
    }

    if (const int code = runCookerProcess(result.source); code != 0) {
        result.error = std::format("the cooker failed (exit code {})", code);
    }
    return result;
}

void AssetManager::reload(const Guid& guid)
{
    const ManifestEntry* entry = m_manifest.find(guid);
    if (!entry) {
        return;
    }
    if (!m_desc.cookerExe.empty() && !runCooker(entry->source)) {
        return;
    }
    if (m_records[guid].refs > 0) {
        startLoad(guid);
    }
}

} // namespace ember::asset
