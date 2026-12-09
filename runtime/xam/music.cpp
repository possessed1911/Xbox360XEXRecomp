// The music player app (XMP): the title's own playlists of its song files, and the player's playlists from the
// music folder beside the executable, each folder in it one playlist, empty or not, and songs loose in it one more.
// Songs play on a host voice of their own, as the console's player mixes them past the title's audio.
#include <algorithm>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cwctype>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <thread>

#include "app/app.h"
#include "audio/song_player.h"
#include "core/log.h"
#include "xam/xam.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mfapi.h>
#include <objbase.h>

namespace xam {

using namespace kernel;
namespace fs = std::filesystem;

namespace {

// messages: client first in every block
constexpr uint32_t kPlayTitlePlaylist = 0x70002;  // playlist, first song
constexpr uint32_t kContinue = 0x70003;
constexpr uint32_t kStop = 0x70004;
constexpr uint32_t kPause = 0x70005;
constexpr uint32_t kNext = 0x70006;
constexpr uint32_t kPrevious = 0x70007;
constexpr uint32_t kSetBehavior = 0x70008;  // playback mode, repeat mode, flags
constexpr uint32_t kGetState = 0x70009;  // state out
constexpr uint32_t kSetVolume = 0x7000C;  // float
constexpr uint32_t kCreateTitlePlaylist = 0x7000D;
constexpr uint32_t kCurrentSong = 0x7000E;  // 0, song info out
constexpr uint32_t kDeleteTitlePlaylist = 0x70013;  // playlist
constexpr uint32_t kOverride = 0x7001A;
constexpr uint32_t kPlaybackControl = 0x7001B;  // two outs, both 0 while the title has control
constexpr uint32_t kUserPlaylistsOpen = 0x70025;
constexpr uint32_t kTitlePlaylistSize = 0x7002E;  // song count, size out
constexpr uint32_t kPlayUserPlaylist = 0x7003B;  // a user playlist's info, inline

// create title playlist block: the title's storage for it is the handle
constexpr uint32_t kCreateStorage = 0x4;
constexpr uint32_t kCreateSongs = 0xC;
constexpr uint32_t kCreateCount = 0x10;
constexpr uint32_t kCreateHandleOut = 0x20;
constexpr uint32_t kStorageSize = 0x10;
// XMP_SONGDESCRIPTOR: wide string pointers to the file path and title
constexpr uint32_t kSongSize = 0x24;
constexpr uint32_t kSongPath = 0x0;
constexpr uint32_t kSongTitle = 0x4;
// a user playlist's info: our index at 0, name at 0x23C
constexpr uint32_t kUserPlaylistSize = 0x334;
constexpr uint32_t kUserPlaylistName = 0x23C;
constexpr uint32_t kUserPlaylistNameChars = (kUserPlaylistSize - kUserPlaylistName) / 2;
// song info: 0 at its start with no song, the title at 0x240
constexpr uint32_t kInfoTitle = 0x240;
constexpr uint32_t kInfoTitleChars = 128;

constexpr uint32_t kIdle = 0;
constexpr uint32_t kPlaying = 1;
constexpr uint32_t kPaused = 2;
constexpr uint32_t kShuffle = 1;  // playback mode
constexpr uint32_t kNoRepeat = 1;  // repeat mode

struct Song {
    std::string console_path;  // a title song, read through the game's files
    fs::path host_path;  // the player's own
    std::u16string title;
};

struct UserPlaylist {
    std::u16string name;
    std::vector<fs::path> songs;
};

std::mutex g_lock;
std::condition_variable g_wake;
std::map<uint32_t, std::vector<Song>> g_title_playlists;  // by handle
std::vector<Song> g_songs;  // the playlist playing
std::vector<size_t> g_order;
size_t g_at = 0;
uint32_t g_state = kIdle;
uint32_t g_mode = 0;
uint32_t g_repeat = 0;
float g_volume = 1.0f;
uint64_t g_serial = 0;  // moves on whenever another song, or none, should play
bool g_started = false;

std::u16string ReadWide(uint32_t va) {
    std::u16string s;
    constexpr size_t kMaxChars = 1024;
    if (!va) return s;
    for (uint16_t c = R16(va); c && s.size() < kMaxChars; c = R16(va + uint32_t(s.size()) * 2)) s.push_back(c);
    return s;
}

void PutBe16(uint8_t* p, uint16_t v) {
    p[0] = uint8_t(v >> 8);
    p[1] = uint8_t(v);
}

bool IsSong(const fs::path& p) {
    std::wstring ext = p.extension().wstring();
    std::transform(ext.begin(), ext.end(), ext.begin(), std::towlower);
    for (const wchar_t* e : {L".mp3", L".wma", L".m4a", L".aac", L".flac", L".wav"}) {
        if (ext == e) return true;
    }
    return false;
}

std::vector<fs::path> SongsIn(const fs::path& dir) {
    std::vector<fs::path> songs;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (e.is_regular_file(ec) && IsSong(e.path())) songs.push_back(e.path());
    }
    std::sort(songs.begin(), songs.end());
    return songs;
}

std::vector<UserPlaylist> UserPlaylists() {
    fs::path root = app::ExeDir() / "music";
    std::vector<UserPlaylist> lists;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(root, ec)) {
        if (!e.is_directory(ec)) continue;
        lists.push_back({e.path().filename().u16string(), SongsIn(e.path())});
    }
    std::sort(lists.begin(), lists.end(), [](const UserPlaylist& x, const UserPlaylist& y) { return x.name < y.name; });
    UserPlaylist loose{u"Music", SongsIn(root)};
    if (!loose.songs.empty()) lists.insert(lists.begin(), std::move(loose));
    return lists;
}

std::vector<Song> UserPlaylistSongs(uint32_t index) {
    std::vector<UserPlaylist> lists = UserPlaylists();
    std::vector<Song> songs;
    if (index >= lists.size()) return songs;
    for (const fs::path& p : lists[index].songs) songs.push_back({{}, p, p.stem().u16string()});
    return songs;
}

void Order() {
    g_order.resize(g_songs.size());
    for (size_t i = 0; i < g_order.size(); i++) g_order[i] = i;
    static std::mt19937 random{std::random_device{}()};
    if (g_mode == kShuffle) std::shuffle(g_order.begin(), g_order.end(), random);
}

const Song& Current() { return g_songs[g_order[g_at]]; }

// a step past either end repeats the playlist, or with no repeat the last step ends it
void Step(int by) {
    if (g_songs.empty()) return;
    bool past = by > 0 ? g_at + 1 >= g_songs.size() : g_at == 0;
    if (!past) {
        g_at += by;
    } else if (g_repeat == kNoRepeat) {
        if (by > 0) g_state = kIdle;
    } else if (by > 0) {
        Order();
        g_at = 0;
    } else {
        g_at = g_songs.size() - 1;
    }
    g_serial++;
}

void PlayerThread();

void Start(std::vector<Song> songs) {
    g_songs = std::move(songs);
    g_at = 0;
    Order();
    g_state = g_songs.empty() ? kIdle : kPlaying;
    g_serial++;
    if (g_started) return;
    g_started = true;
    std::thread(PlayerThread).detach();
}

bool ReadSong(const Song& s, std::vector<uint8_t>& file) {
    if (!s.console_path.empty()) return ReadGameFile(s.console_path, file);
    std::ifstream f(s.host_path, std::ios::binary);
    file.assign(std::istreambuf_iterator<char>(f), {});
    return !file.empty();
}

void PlayerThread() {
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    MFStartup(MF_VERSION, MFSTARTUP_LITE);
    audio::SongPlayer player;
    uint64_t serial = 0;
    size_t failures = 0;
    for (;;) {
        Song next;
        bool load = false;
        bool paused = true;
        float volume = 1.0f;
        {
            std::unique_lock lock(g_lock);
            g_wake.wait_for(lock, std::chrono::milliseconds(10));
            if (serial != g_serial) {
                serial = g_serial;
                load = g_state != kIdle;
                if (load) next = Current();
                else player.Stop();
            }
            paused = g_state != kPlaying;
            volume = g_volume;
        }
        bool ended = false;
        if (load) {
            std::vector<uint8_t> file;
            fs::path name = next.console_path.empty() ? next.host_path : fs::path(next.console_path);
            if (ReadSong(next, file) && player.Load(file, name.filename().wstring())) {
                failures = 0;
            } else {
                LOGE("music player: %s could not be played", reinterpret_cast<const char*>(name.u8string().c_str()));
                failures++;
                ended = true;
            }
        }
        player.SetVolume(volume);
        player.SetPaused(paused);
        if (!paused && !ended) ended = player.Pump();
        if (!ended) continue;
        std::lock_guard lock(g_lock);
        if (serial != g_serial) continue;
        if (failures >= g_songs.size()) g_state = kIdle;
        Step(1);
    }
}

void CreateTitlePlaylist(uint32_t block) {
    uint32_t handle = R32(block + kCreateStorage);
    uint32_t songs = R32(block + kCreateSongs);
    std::vector<Song> list;
    for (uint32_t i = 0; i < R32(block + kCreateCount); i++) {
        uint32_t song = songs + i * kSongSize;
        std::u16string path = ReadWide(R32(song + kSongPath));
        Song s{std::string(path.begin(), path.end()), {}, ReadWide(R32(song + kSongTitle))};
        if (s.title.empty()) s.title = fs::path(s.console_path).stem().u16string();
        list.push_back(std::move(s));
    }
    g_title_playlists[handle] = std::move(list);
    if (uint32_t out = R32(block + kCreateHandleOut)) W32(out, handle);
}

void WriteSongInfo(uint32_t out) {
    if (!out) return;
    bool song = g_state != kIdle && !g_songs.empty();
    W32(out, song);
    std::u16string title = song ? Current().title : std::u16string();
    title.resize(std::min<size_t>(title.size(), kInfoTitleChars - 1));
    for (uint32_t i = 0; i < kInfoTitleChars; i++) W16(out + kInfoTitle + i * 2, i < title.size() ? title[i] : 0);
}

}  // namespace

bool MusicMessage(uint32_t message, uint32_t block, uint32_t& result) {
    result = kErrorSuccess;
    std::lock_guard lock(g_lock);
    switch (message) {
    case kPlayTitlePlaylist: {
        auto it = g_title_playlists.find(R32(block + 4));
        Start(it != g_title_playlists.end() ? it->second : std::vector<Song>());
        break;
    }
    case kContinue:
        if (g_state == kPaused) g_state = kPlaying;
        break;
    case kStop:
        g_state = kIdle;
        g_serial++;
        break;
    case kPause:
        if (g_state == kPlaying) g_state = kPaused;
        break;
    case kNext:
        Step(1);
        break;
    case kPrevious:
        Step(-1);
        break;
    case kSetBehavior:
        g_mode = R32(block + 4);
        g_repeat = R32(block + 8);
        break;
    case kGetState:
        if (uint32_t out = R32(block + 4)) W32(out, g_state);
        break;
    case kSetVolume:
        g_volume = std::bit_cast<float>(R32(block + 4));
        break;
    case kCreateTitlePlaylist:
        CreateTitlePlaylist(block);
        break;
    case kCurrentSong:
        WriteSongInfo(R32(block + 8));
        break;
    case kDeleteTitlePlaylist:
        g_title_playlists.erase(R32(block + 4));
        break;
    case kPlaybackControl:
        for (uint32_t out : {R32(block + 4), R32(block + 8)}) {
            if (out) W32(out, 0);
        }
        break;
    case kTitlePlaylistSize:
        if (uint32_t out = R32(block + 8)) W32(out, kStorageSize);
        break;
    case kPlayUserPlaylist:
        Start(UserPlaylistSongs(R32(block + 4)));
        break;
    case kOverride:
    case kUserPlaylistsOpen:
        break;
    default:
        return false;
    }
    g_wake.notify_all();
    return true;
}

void ListUserPlaylists(Enumerator& e, uint32_t count) {
    e.item_size = kUserPlaylistSize;
    e.per_call = std::max(count, 1u);
    std::vector<UserPlaylist> lists = UserPlaylists();
    for (uint32_t i = 0; i < lists.size(); i++) {
        std::vector<uint8_t> info(kUserPlaylistSize);
        info[3] = uint8_t(i);  // the index's low byte, titles list 32 at most
        std::u16string name = lists[i].name.substr(0, kUserPlaylistNameChars - 1);
        for (size_t c = 0; c < name.size(); c++) PutBe16(&info[kUserPlaylistName + c * 2], name[c]);
        e.items.push_back(std::move(info));
    }
}

}  // namespace xam
