#pragma once
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "xex/xex.h"

namespace xex {

// An STFS package (CON, LIVE or PIRS), the container title updates and downloadable content come in. Read only
// packages keep each file in consecutive blocks, the only layout read here.
struct Package {
    struct File {
        std::string name;  // inside a folder as "folder\name"
        std::vector<uint8_t> data;
    };
    uint32_t title_id = 0;
    std::vector<File> files;

    bool Load(const std::vector<uint8_t>& file, std::string& error);
    const File* Find(const std::string& name) const;  // any case
};

// a package's content type
constexpr uint32_t kMarketplaceContent = 0x2;  // downloadable content
constexpr uint32_t kInstallerContent = 0xB0000;  // as title updates come

// the header fields read without loading the package
struct PackageInfo {
    uint32_t content_type = 0;
    uint32_t title_id = 0;
    std::string content_id;    // hex, the file name it is installed under
    std::string display_name;  // in the first language
};

bool IsPackage(const uint8_t* p, size_t size);  // by its magic
bool ReadPackageInfo(const std::filesystem::path& path, PackageInfo& info);
std::vector<std::filesystem::path> PackagesIn(const std::filesystem::path& dir);  // sorted by name

// the update's patch for xex_name (default.xex takes default.xexp) applied to img
bool ApplyUpdate(const Package& update, const std::string& xex_name, Image& img, std::string& error);

}  // namespace xex
