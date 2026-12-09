#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>

#include "app/app.h"
#include "xam/xam.h"

namespace xam {

std::string Gamertag() {
    std::string tag;
    {
        std::lock_guard lock(app::UiLock());
        tag = app::Get().gamertag;
    }
    if (tag.empty()) return kGamertag;
    if (tag.size() > 15) tag.resize(15);
    return tag;
}

}  // namespace xam

namespace kernel {

using namespace xam;

namespace {

constexpr uint32_t kSignedInLocally = 1;
constexpr uint32_t kSignedInToLive = 2;

bool SignedIn(uint32_t user) { return user == 0; }

}  // namespace

// (user, type, XUID out)
XAM_EXPORT(0x20A, XamUserGetXUID) {
    if (!SignedIn(a[0])) return kErrorNoSuchUser;
    W64(a[2], kOfflineXuid);
    return kErrorSuccess;
}

XAM_EXPORT(0x210, XamUserGetSigninState) {
    return SignedIn(a[0]) ? (app::Get().live_signin ? kSignedInToLive : kSignedInLocally) : 0;
}

// (user, flags, info out): the profile, signed in locally or to LIVE
XAM_EXPORT(0x227, XamUserGetSigninInfo) {
    constexpr uint32_t kNoSuchUser = 0x80070525;  // ERROR_NO_SUCH_USER as an HRESULT
    // XUSER_SIGNIN_INFO: xuid, info flags, signin state, guest number, sponsor user, name
    constexpr uint32_t kInfoSize = 0x28;
    constexpr uint32_t kInfoState = 0xC;
    constexpr uint32_t kInfoName = 0x18;
    constexpr uint32_t kNameChars = 16;
    if (!SignedIn(a[0])) return kNoSuchUser;
    uint32_t info = a[2];
    std::memset(HostPtr(info), 0, kInfoSize);
    W64(info, kOfflineXuid);
    W32(info + kInfoState, app::Get().live_signin ? kSignedInToLive : kSignedInLocally);
    const std::string tag = xam::Gamertag();
    const uint32_t copy_len = std::min<uint32_t>(uint32_t(tag.size()), kNameChars - 1u);
    for (uint32_t i = 0; i < copy_len; i++) W8(info + kInfoName + i, uint8_t(tag[i]));
    return kErrorSuccess;
}

// (user, buffer, size): the profile's gamertag
XAM_EXPORT(0x20E, XamUserGetName) {
    if (!SignedIn(a[0])) return kErrorNoSuchUser;
    if (!a[1] || !a[2]) return kErrorInvalidParameter;
    const std::string tag = xam::Gamertag();
    uint32_t max_chars = std::min<uint32_t>(a[2], 16u) - 1u;
    uint32_t copy_len = std::min<uint32_t>(uint32_t(tag.size()), max_chars);
    std::memcpy(HostPtr(a[1]), tag.data(), copy_len);
    W8(a[1] + copy_len, 0);
    return kErrorSuccess;
}

// (user, privilege, result out): no parental limits
XAM_EXPORT(0x212, XamUserCheckPrivilege) {
    if (a[0] != kUserIndexNone && !SignedIn(a[0])) return kErrorNoSuchUser;
    if (a[2]) W32(a[2], 1);
    return kErrorSuccess;
}

// (user, XUIDs, count, result out, overlapped): no friends offline
XAM_EXPORT(0x213, XamUserAreUsersFriends) {
    if (a[3]) W32(a[3], 0);
    return Complete(a[4], kErrorSuccess);
}

// (title, user, XUID, flags, offset, count, buffer size out, handle out)
XAM_EXPORT(0x2EE, XamUserCreateAchievementEnumerator) {
    constexpr uint32_t kDetailsBytes = 0x24;
    constexpr uint32_t kStringBytes = 464;
    constexpr uint32_t kAchievedFlags = 0x00030000u;
    uint32_t user = a[1];
    uint32_t flags = a[3];
    uint32_t offset = a[4];
    uint32_t count = a[5];
    if (user >= 4 || !count || !a[7]) return kErrorInvalidParameter;

    uint32_t entry_size = kDetailsBytes + ((flags & 7u) ? kStringBytes : 0u);
    if (a[6]) W32(a[6], entry_size * count);

    std::vector<Achievement> list = xam::Achievements();
    size_t cur = std::min<size_t>(offset, list.size());

    auto e = std::make_shared<Enumerator>();
    e->item_size = entry_size;
    e->per_call = count;
    e->write = [list = std::move(list), flags, count, cur, entry_size](uint32_t guest_buf, uint32_t buf_size,
                                                                        uint32_t& written) mutable -> uint32_t {
        if (!guest_buf || buf_size < entry_size) return kErrorInsufficientBuffer;
        size_t avail = cur < list.size() ? list.size() - cur : 0;
        size_t n = std::min<size_t>({avail, count, buf_size / entry_size});
        if (!n) {
            written = 0;
            return kErrorNoMoreFiles;
        }
        std::memset(HostPtr(guest_buf), 0, n * kDetailsBytes);
        uint32_t str_va = guest_buf + uint32_t(n * kDetailsBytes);
        uint32_t str_end = guest_buf + buf_size;

        auto write_utf16 = [&](const std::string& s) -> uint32_t {
            std::vector<uint16_t> u16;
            u16.reserve(s.size() + 1);
            for (size_t i = 0; i < s.size();) {
                uint8_t c = uint8_t(s[i]);
                uint32_t cp = '?';
                if (c < 0x80) {
                    cp = c;
                    i += 1;
                } else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
                    cp = ((c & 0x1Fu) << 6) | (uint8_t(s[i + 1]) & 0x3Fu);
                    i += 2;
                } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
                    cp = ((c & 0x0Fu) << 12) | ((uint8_t(s[i + 1]) & 0x3Fu) << 6) | (uint8_t(s[i + 2]) & 0x3Fu);
                    i += 3;
                } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
                    cp = ((c & 0x07u) << 18) | ((uint8_t(s[i + 1]) & 0x3Fu) << 12) |
                         ((uint8_t(s[i + 2]) & 0x3Fu) << 6) | (uint8_t(s[i + 3]) & 0x3Fu);
                    i += 4;
                } else {
                    i += 1;
                }
                if (cp <= 0xFFFFu) {
                    u16.push_back(uint16_t(cp));
                } else {
                    cp -= 0x10000u;
                    u16.push_back(uint16_t(0xD800u + (cp >> 10)));
                    u16.push_back(uint16_t(0xDC00u + (cp & 0x3FFu)));
                }
            }
            u16.push_back(0);
            uint32_t bytes = uint32_t(u16.size() * sizeof(uint16_t));
            if (str_va > str_end || bytes > str_end - str_va) return 0;
            uint32_t out_va = str_va;
            for (uint16_t ch : u16) {
                W16(str_va, ch);
                str_va += 2;
            }
            return out_va;
        };

        for (size_t i = 0; i < n; i++, cur++) {
            const Achievement& ach = list[cur];
            uint32_t at = guest_buf + uint32_t(i * kDetailsBytes);
            W32(at + 0x00, ach.id);
            W32(at + 0x04, (flags & 1u) ? write_utf16(ach.name) : 0u);
            W32(at + 0x08, (flags & 2u) ? write_utf16(ach.description) : 0u);
            W32(at + 0x0C, (flags & 4u) ? write_utf16(ach.locked_description) : 0u);
            W32(at + 0x10, ach.image);
            W32(at + 0x14, ach.gamerscore);
            if (ach.unlocked) {
                uint64_t ft = (ach.unlocked + 11644473600ull) * 10000000ull;
                W32(at + 0x18, uint32_t(ft & 0xFFFFFFFFu));
                W32(at + 0x1C, uint32_t(ft >> 32));
                W32(at + 0x20, kAchievedFlags);
            }
        }
        written = uint32_t(n);
        return kErrorSuccess;
    };
    W32(a[7], NewEnumerator(e));
    return kErrorSuccess;
}

// (user, title, small picture id, large picture id, count, overlapped): XUserAwardGamerPicture, no pictures to award
XAM_EXPORT(0x2F0, XamWriteGamerTile) { return Complete(a[5], kErrorSuccess); }

namespace {

// A setting id carries its data type in bits 28 to 31 and its largest size in bits 16 to 27. Values the title wrote
// are kept in the data folder: the XUSER_DATA value bytes, or the bytes a binary or string value points at.
constexpr uint32_t kTypeUnicode = 4;
constexpr uint32_t kTypeBinary = 6;
// XUSER_PROFILE_SETTING: source, user index or XUID, setting id, XUSER_DATA (type, value)
constexpr uint32_t kSettingSize = 0x28;
constexpr uint32_t kSettingSource = 0x0;
constexpr uint32_t kSettingUser = 0x8;
constexpr uint32_t kSettingId = 0x10;
constexpr uint32_t kSettingType = 0x18;
constexpr uint32_t kSettingValue = 0x20;
constexpr uint32_t kSourceNoValue = 0;
constexpr uint32_t kSourceDefault = 1;
constexpr uint32_t kSourceTitle = 2;
// the dashboard's controller vibration setting, on until a profile turns it off as on the console
constexpr uint32_t kControllerVibration = 0x10040003;
constexpr uint32_t kResultHeader = 8;  // XUSER_READ_PROFILE_SETTING_RESULT: count, settings

uint32_t TypeOf(uint32_t id) { return id >> 28; }
uint32_t MaxSize(uint32_t id) { return (id >> 16) & 0xFFF; }
bool Pointed(uint32_t id) { return TypeOf(id) == kTypeBinary || TypeOf(id) == kTypeUnicode; }

std::mutex g_lock;
std::map<uint32_t, std::vector<uint8_t>> g_settings;
bool g_loaded = false;

std::string SettingsFile() { return DataDir() + "/profile.bin"; }

void Load() {
    if (g_loaded) return;
    g_loaded = true;
    FILE* f = std::fopen(SettingsFile().c_str(), "rb");
    if (!f) return;
    uint32_t head[2];
    while (std::fread(head, sizeof(head), 1, f) == 1) {
        std::vector<uint8_t> value(head[1]);
        if (head[1] && std::fread(value.data(), 1, head[1], f) != head[1]) break;
        g_settings[head[0]] = std::move(value);
    }
    std::fclose(f);
}

void Save() {
    FILE* f = std::fopen(SettingsFile().c_str(), "wb");
    if (!f) return;
    for (auto& [id, value] : g_settings) {
        uint32_t head[2] = {id, uint32_t(value.size())};
        std::fwrite(head, sizeof(head), 1, f);
        std::fwrite(value.data(), 1, value.size(), f);
    }
    std::fclose(f);
}

// the bytes a setting takes after the settings array: its largest size, stored value or not, as titles check it
uint32_t ExtraSize(uint32_t id) { return Pointed(id) ? MaxSize(id) : 0; }

void PutSetting(uint32_t at, uint32_t user, uint32_t id, uint32_t& extra) {
    std::memset(HostPtr(at), 0, kSettingSize);
    W32(at + kSettingUser, user);
    W32(at + kSettingId, id);
    W8(at + kSettingType, uint8_t(TypeOf(id)));
    auto it = g_settings.find(id);
    if (it == g_settings.end()) {
        bool vibration = id == kControllerVibration;
        W32(at + kSettingSource, vibration ? kSourceDefault : kSourceNoValue);
        if (vibration) W32(at + kSettingValue, 1);
        return;
    }
    const std::vector<uint8_t>& value = it->second;
    W32(at + kSettingSource, kSourceTitle);
    if (!Pointed(id)) {
        std::memcpy(HostPtr(at + kSettingValue), value.data(), std::min<size_t>(value.size(), 8));
        return;
    }
    std::memcpy(HostPtr(extra), value.data(), value.size());
    W32(at + kSettingValue, uint32_t(value.size()));
    W32(at + kSettingValue + 4, extra);
    extra += uint32_t(value.size());
}

}  // namespace

// (title, user, XUID count, XUIDs, setting count, setting ids, buffer size in out, buffer, overlapped)
XAM_EXPORT(0x219, XamUserReadProfileSettings) {
    uint32_t user = a[1];
    uint32_t count = a[4];
    uint32_t ids = a[5];
    uint32_t buffer = a[7];
    std::lock_guard<std::mutex> lock(g_lock);
    Load();
    uint32_t need = kResultHeader + count * kSettingSize;
    for (uint32_t i = 0; i < count; i++) need += ExtraSize(R32(ids + i * 4));
    if (!buffer || R32(a[6]) < need) {
        W32(a[6], need);
        return kErrorInsufficientBuffer;
    }
    uint32_t settings = buffer + kResultHeader;
    uint32_t extra = settings + count * kSettingSize;
    W32(buffer, count);
    W32(buffer + 4, settings);
    for (uint32_t i = 0; i < count; i++) PutSetting(settings + i * kSettingSize, user, R32(ids + i * 4), extra);
    return Complete(a[8], kErrorSuccess);
}

// (title, user, count, settings, overlapped)
XAM_EXPORT(0x21A, XamUserWriteProfileSettings) {
    std::lock_guard<std::mutex> lock(g_lock);
    Load();
    for (uint32_t i = 0; i < a[2]; i++) {
        uint32_t at = a[3] + i * kSettingSize;
        uint32_t id = R32(at + kSettingId);
        const uint8_t* p = static_cast<const uint8_t*>(HostPtr(at + kSettingValue));
        size_t size = 8;
        if (Pointed(id)) {
            size = std::min(R32(at + kSettingValue), MaxSize(id));
            p = static_cast<const uint8_t*>(HostPtr(R32(at + kSettingValue + 4)));
        }
        g_settings[id].assign(p, p + size);
    }
    Save();
    return Complete(a[4], kErrorSuccess);
}

}  // namespace kernel
