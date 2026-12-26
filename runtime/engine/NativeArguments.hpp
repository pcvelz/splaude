#pragma once

#include "engine/Engine.hpp"
#include "engine/RuntimeResources.hpp"

#include <cstdint>
#include <stdexcept>

namespace splash::engine {

class UsageError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

class ModelRootError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// The serve-native command line; server/server.py `_native_command` writes it.
struct NativeArguments final {
  // Its model is as served for maxContext (model::servedFor); an empty cacheRoot stands for
  // ~/Library/Caches/Splash/prefix-cache.
  RuntimeResourcesConfig resources{.cacheDisk = {.automatic = true}};
  // Zero for auto.
  uint32_t maxContext = 0;
  SchedulerConfig scheduling;
  // --keep-replies on|off: a request's end keeps the reply's newest state,
  // which a reclaim writes to the SSD cache rather than drops.
  bool keepReplies = false;
  // --hold-replies SECONDS|off: also holds that state, and the one before
  // the generation prompt, out of a reclaim's first pass that long; zero for
  // off. Implies --keep-replies.
  double holdRepliesSeconds = 0.0;
  uint32_t gpuSharePercent = 100;
  bool preventIdleSleep = true;
};

// Also inspects the model root. Throws UsageError or ModelRootError.
[[nodiscard]] NativeArguments parseNativeArguments(int argc,
                                                   const char *const *argv);

} // namespace splash::engine
