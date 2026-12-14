#include "EngineHarness.hpp"
#include "EngineTestSupport.hpp"
#include "TestCache.hpp"
#include "TestChecks.hpp"
#include "TestEngine.hpp"
#include "TestExecutor.hpp"
#include "TestKvPool.hpp"
#include "TestRegistry.hpp"
#include "benchmarks/PrefillWork.hpp"
#include "engine/Engine.hpp"

#include <algorithm>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>

using namespace splash;
using namespace splash::engine;
using benchmark::draftContextRows;
using splash::test::capturedStates;
using splash::test::Events;
using splash::test::GovernedHost;
using splash::test::Executor;
using splash::test::guardReleases;
using splash::test::idle;
using splash::test::OffloadControl;
using splash::test::request;
using splash::test::State;

namespace {

using splash::test::require;

// The harness ticked at a test's instant: its clock moves there first and
// never back (a test written for 0 ticks at the harness's start).
bool tickAt(test::EngineHarness &h, double now) {
  if (now > h.now())
    h.advanceTo(now);
  return h.tick();
}

// Ticks on from `now` until done() holds, as the harness runs
// (EngineHarness::runUntil); `now` follows its clock.
void tickUntil(test::EngineHarness &h, double &now, const std::function<bool()> &done, const char *message) {
  if (now > h.now())
    h.advanceTo(now);
  h.runUntil(done, message, 1000);
  now = h.now() + 1;
}

// Ticks as the harness runs until the engine has published `publications`
// checkpoints.
void runUntilCheckpoint(test::EngineHarness &h, uint64_t publications) {
  h.runUntil([&] { return h.engine.snapshot().checkpointPublications >= publications; },
             "engine did not publish the expected checkpoint");
}

void testConcurrentProgressRetainsAtMostOnePointPerLane() {
  test::EngineHarness h({.pages = 2048, .engine = {.prefillCheckpointTokens = 4096},
                         .shape = [](Executor &shape) { shape.maximumLanes = 2; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(25001, 20);
  engine.submit(request(410, prompt));
  engine.submit(request(411, prompt));
  uint32_t maximumEntries = 0;
  for (uint32_t step = 0; step < 128 && !idle(engine); ++step) {
    static_cast<void>(tickAt(h, step + 1));
    maximumEntries =
        std::max(maximumEntries, resources.snapshot().stateCache.entries);
  }
  // 24576 lies within one prefill chunk of the replay boundary at 24992; the
  // last checkpoint, at 20480, stays beside the replay state.
  const uint32_t checkpoints = 5;
  require(idle(engine) && events.completedCount == 2 &&
              engine.snapshot().checkpointPublications >= checkpoints &&
              engine.snapshot().checkpointPublications <= 2 * checkpoints &&
              engine.snapshot().cacheHits == 1 &&
              executor.prefillRows == prompt.size() * 2 - 24992 &&
              maximumEntries <= 2 &&
              resources.snapshot().stateCache.entries == 2 &&
              resources.snapshot().stateCache.checkpointEntries == 1,
          "concurrent prompts accumulated progress states beyond their active lanes");
}

void testSharedCheckpointSurvivesPeerRollingReplacement() {
  test::EngineHarness h({.pages = 2048, .shape = [](Executor &shape) { shape.maximumLanes = 2; }});
  engine::Cache &resources = h.cache;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  std::vector<uint32_t> original(25001, 20);
  auto background = request(412, original);
  background.priority = RequestPriority::Background;
  engine.submit(std::move(background));
  runUntilCheckpoint(h, 1);
  std::vector<uint32_t> branch = original;
  std::fill(branch.begin() + kPrefillCheckpointTokens, branch.end(), 21);
  auto foreground = request(413, branch);
  foreground.priority = RequestPriority::Foreground;
  engine.submit(std::move(foreground));
  runUntilCheckpoint(h, 2);
  require(resources.lookup(original, {}).resumeBoundary() == kPrefillCheckpointTokens,
          "rolling a shared checkpoint retired the paused peer's recovery point");
  engine.cancel(412, 0.0);
  engine.cancel(413, 0.0);
  h.runUntilIdle();
  require(events.failedCount == 0, "shared checkpoint cancellation failed");
}

void testRepeatedRetriesRollTheRestoredCheckpoint() {
  test::EngineHarness h({.pages = 2048, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(40001, 31);
  for (uint32_t attempt = 0; attempt < 3; ++attempt) {
    engine.submit(request(500 + attempt, prompt));
    runUntilCheckpoint(h, attempt + 1);
    require(events.starts.back() == attempt * kPrefillCheckpointTokens &&
                resources.snapshot().stateCache.entries == 1 &&
                resources.snapshot().stateCache.checkpointEntries == 1,
            "retry promoted or accumulated intermediate checkpoints");
    engine.cancel(500 + attempt, 0.0);
    h.runUntilIdle();
  }
  engine.submit(request(503, prompt));
  h.runUntilIdle();
  // Of its checkpoints only the last, at 36864, stays beside its replay state.
  require(events.starts.back() == 3 * kPrefillCheckpointTokens &&
              executor.prefillRows == prompt.size() &&
              resources.snapshot().stateCache.entries == 2 &&
              resources.snapshot().stateCache.checkpointEntries == 1 &&
              resources.lookup(std::vector<uint32_t>(36865, 31), {}).resumeBoundary() == 36864,
          "successful retry recomputed or retained superseded recovery states");
}

void testRetryCancelledBeforeNextCheckpointKeepsItsSource() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(25001, 32);
  engine.submit(request(510, prompt));
  runUntilCheckpoint(h, 1);
  engine.cancel(510, 0.0);
  h.runUntilIdle();
  for (uint32_t id : {511U, 512U}) {
    engine.submit(request(id, prompt));
    require(tickAt(h, 1) && engine.commandInFlight() &&
                events.starts.back() == kPrefillCheckpointTokens,
            "retry did not restore the previous progress point");
    engine.cancel(id, 0.0);
    h.runUntilIdle();
    require(resources.lookup(prompt, {}).resumeBoundary() ==
                    kPrefillCheckpointTokens &&
                resources.snapshot().stateCache.checkpointEntries == 1,
            "cancelled retry lost or promoted its unchanged recovery point");
  }
}

// A restored endpoint becomes ordinary where it is, on disk too when no
// cache slot takes its RAM copy, and its loss is then a lost state.
void testRestoredCheckpointAtReplayEndBecomesOrdinary() {
  for (bool disk : {false, true}) {
    for (uint32_t suffix : {1U, 31U}) {
      test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
      engine::Cache &resources = h.cache;
      Executor &executor = h.model;
      Events &events = h.events;
      engine::Engine &engine = h.engine;
      // The test counts every state's buffers taken; a decode that captures
      // states takes those of the page the 4127-token prompt's output reaches.
      executor.decodeStateCaptures = false;
      if (disk) {
        executor.deniedReservations = 1000;
        executor.stateTier = std::make_shared<OffloadControl>();
        executor.stateTier->ready = true;
        executor.restoreControl->ready = true;
        executor.restoreControl->promotionDenied = true;
      }
      const std::vector<uint32_t> prompt(25001, 33);
      engine.submit(request(520, prompt));
      runUntilCheckpoint(h, 1);
      engine.cancel(520, 0.0);
      h.runUntilIdle();
      const uint32_t taken = executor.reservations + executor.diskSnapshots;
      std::vector<uint32_t> shorter(
          prompt.begin(), prompt.begin() + kPrefillCheckpointTokens + suffix);
      engine.submit(request(521, shorter));
      h.runUntilIdle();
      const auto states = resources.snapshot().stateCache;
      require(events.starts.back() == kPrefillCheckpointTokens &&
                  executor.reservations + executor.diskSnapshots == taken &&
                  engine.snapshot().deduplicatedStatePublications == 1 &&
                  states.entries == 1 && states.checkpointEntries == 0 &&
                  states.promotionsSkipped == (disk ? 1 : 0) &&
                  resources.lookup(shorter, {}).resumeBoundary() ==
                      kPrefillCheckpointTokens,
              "restored replay endpoint was copied or retired as temporary");
      auto held = resources.lookup(shorter, {});
      const uint64_t block = held.state->kvBlock();
      const CompositeState *copy = held.state->state().get();
      held = {};
      resources.discardState(block, copy);
      require(resources.lookup(shorter, {}).lostState,
              "the loss of a restored replay endpoint was not a lost state");
    }
  }
}

void testRetryRetiresCheckpointAtDeeperJunction() {
  test::EngineHarness h({.pages = 2048,
                         .engine = {.prefillCheckpointTokens = 8192},
                         .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(30001, 34);
  engine.submit(request(530, prompt));
  runUntilCheckpoint(h, 2);
  require(tickAt(h, 50) && tickAt(h, 51) && !engine.commandInFlight() &&
              executor.requests.at(530).position == 18432,
          "fixture did not commit past the last recovery point");
  engine.cancel(530, 0.0);
  h.runUntilIdle();
  // Another conversation leaves the prompt at 18432 and goes on to a state
  // of its own, so the retry's matched KV ends at a branch point.
  std::vector<uint32_t> branch(prompt.begin(), prompt.begin() + 18432);
  branch.resize(18432 + KvCache::pageTokens, 35);
  resources.beginRequest(999);
  require(resources.ensureTokens(999, branch.size()).granted(), "branch fixture KV failed");
  resources.publishCompositeState(
      test::publishBlocks(resources, 999, branch, static_cast<uint32_t>(branch.size())),
      std::make_shared<State>(), false);
  resources.endRequest(999);
  engine.submit(request(531, prompt));
  require(tickAt(h, 1) && tickAt(h, 2) &&
              events.starts.back() == 16384 &&
              engine.snapshot().junctionMaterializations == 1 &&
              resources.snapshot().stateCache.entries == 2 &&
              resources.snapshot().stateCache.checkpointEntries == 0,
          "retry kept an earlier recovery point after publishing its junction");
  // Past the junction it checkpoints at 24576, the last before its replay
  // boundary, which stays.
  h.runUntilIdle();
  require(resources.snapshot().stateCache.entries == 4 &&
              resources.snapshot().stateCache.checkpointEntries == 1,
          "retry did not retain its junction, its replay state and its last checkpoint");
}

void testPinnedCheckpointSkipsReplacementButNotOrdinaryState() {
  test::EngineHarness h({.pages = 1024, .engine = {.prefillCheckpointTokens = 4096},
                         .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(18001, 35);
  engine.submit(request(540, prompt));
  runUntilCheckpoint(h, 1);
  auto pinned = resources.lookup(prompt, {});
  require(pinned.resumeBoundary() == 4096,
          "fixture did not pin its checkpoint");
  h.runUntilIdle();
  // The checkpoints at 8192 and 12288 cannot retire the pinned one: their
  // commands capture them in pooled buffers, which go back unpublished.
  // 16384 lies within one prefill chunk of the replay boundary at 17984.
  require(engine.snapshot().checkpointPublications == 1 &&
              engine.snapshot().checkpointPublicationFailures == 2 &&
              executor.reservationAttempts == 4 && executor.captures.size() == 4 &&
              resources.snapshot().stateCache.entries == 2 &&
              resources.snapshot().stateCache.checkpointEntries == 1 &&
              resources.lookup(prompt, {}).resumeBoundary() == 17984,
          "pinned recovery point was overwritten or blocked ordinary publication");
  pinned = {};
  require(test::stateStep(resources).gave() &&
              resources.snapshot().stateCache.checkpointEntries == 0 &&
              resources.lookup(prompt, {}).resumeBoundary() == 17984,
          "released recovery pin did not rejoin the lower-priority queue");
}

// A checkpoint whose predecessor a restore pins is not published, so it
// takes buffers only from the pool or an admission: refused them, it
// recycles no other lane's checkpoint, and its command ends there.
void testPinnedPredecessorTakesNoRoomFromOtherStates() {
  test::EngineHarness h({.pages = 2048, .shape = [](Executor &shape) { shape.maximumLanes = 2; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;
  // A cancelled prefill leaves its checkpoint at 4096 cached.
  const std::vector<uint32_t> other(25001, 41);
  engine.submit(request(1, other));
  runUntilCheckpoint(h, 1);
  engine.cancel(1, 0.0);
  h.runUntilIdle();
  const std::vector<uint32_t> prompt(18001, 42);
  engine.submit(request(2, prompt));
  runUntilCheckpoint(h, 2);
  auto pinned = resources.lookup(prompt, {});
  require(pinned.resumeBoundary() == kPrefillCheckpointTokens &&
              resources.lookup(other, {}).resumeBoundary() == kPrefillCheckpointTokens,
          "fixture did not pin its checkpoint beside the other one");
  // Memory is full: buffers come only from states the cache lets go.
  *executor.evictedStateBytes = 0;
  executor.reservationRoom = [&] {
    if (*executor.evictedStateBytes < 64)
      return false;
    *executor.evictedStateBytes -= 64;
    return true;
  };
  double now = 1000;
  tickUntil(h, now, [&] { return engine.snapshot().checkpointPublicationFailures == 2; },
            "the checkpoints after the pinned one did not fail");
  const auto counters = engine.snapshot();
  require(counters.checkpointPublications == 2 &&
              counters.resources.stateCache.checkpointEvictions == 0 &&
              resources.lookup(other, {}).resumeBoundary() == kPrefillCheckpointTokens,
          "a checkpoint that could not be published recycled another lane's");
  pinned = {};
  engine.cancel(2, 0.0);
  h.runUntilIdle();
}

// A checkpoint whose predecessor a reader pins takes no room before its command:
// unpinned while the command runs, it takes the predecessor's buffers after it;
// still pinned, it is not published.
void testPinnedPredecessorReleasedDuringTheCommand() {
  test::EngineHarness h({.pages = 1024, .engine = {.prefillCheckpointTokens = 4096},
                         .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  bool memoryFull = false;
  executor.reservationRoom = [&] {
    if (*executor.evictedStateBytes >= 64) {
      *executor.evictedStateBytes -= 64;
      return true;
    }
    return !memoryFull;
  };
  // Checkpoints at 4096 and 8192: the command [6144, 8192) ends at the
  // second.
  const std::vector<uint32_t> prompt(3 * 4096 + 1, 43);
  engine.submit(request(1, prompt));
  double now = 1;
  tickUntil(h, now,
            [&] {
              return executor.requests.contains(1) &&
                     executor.requests.at(1).position == 6144 && !engine.commandInFlight();
            },
            "the request did not reach the command before its next checkpoint");
  CacheLookup pinned = resources.lookup(prompt, {});
  require(pinned.resumeBoundary() == 4096, "fixture did not pin the lane's checkpoint");
  // Memory is full: buffers come only from a state the cache lets go.
  memoryFull = true;
  *executor.evictedStateBytes = 0;
  executor.holdPrefillUntil = std::make_shared<std::atomic<bool>>(false);
  require(tickAt(h, now++) && engine.commandInFlight() &&
              executor.requests.at(1).position == 2 * 4096,
          "the command did not run to the next checkpoint");
  pinned = {};
  *executor.holdPrefillUntil = true;
  tickUntil(h, now, [&] { return !engine.commandInFlight(); },
            "the command did not complete");
  const auto counters = engine.snapshot();
  require(counters.checkpointPublications == 2 && counters.checkpointPublicationFailures == 0 &&
              executor.snapshots == 1 &&
              counters.resources.stateCache.checkpointRetirements == 1 &&
              counters.resources.stateCache.evictions == 0 &&
              resources.probe(prompt, {}).cachedTokens() == 2 * 4096,
          "the checkpoint was not taken in its predecessor's buffers once the pin went");
  executor.holdPrefillUntil.reset();
  memoryFull = false;
  tickUntil(h, now, [&] { return idle(engine); }, "the request did not finish");
  require(events.completedCount == 1 && events.failedCount == 0, "the request failed");
}

void testFailedReplacementContinuesWithoutRecoveryPoint() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(25001, 36);
  engine.submit(request(550, prompt));
  runUntilCheckpoint(h, 1);
  executor.denyReservationAt = 2 * kPrefillCheckpointTokens;
  for (uint32_t step = 0; step < 32 &&
       !engine.snapshot().checkpointPublicationFailures; ++step)
    static_cast<void>(tickAt(h, step + 1));
  require(engine.snapshot().checkpointPublicationFailures == 1 &&
              resources.snapshot().stateCache.entries == 0 &&
              events.failedCount == 0,
          "denied replacement kept the retired checkpoint or failed inference");
  // The checkpoints from 12288 on land; the last, at 20480, stays.
  h.runUntilIdle();
  require(events.completedCount == 1 && executor.prefillRows == prompt.size() &&
              resources.snapshot().stateCache.entries == 2 &&
              resources.snapshot().stateCache.checkpointEntries == 1,
          "inference did not recover from a skipped checkpoint publication");
}

void testRollingHandleCannotRetirePromotedState() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(25001, 37);
  engine.submit(request(560, prompt));
  runUntilCheckpoint(h, 1);
  {
    auto existing = resources.lookup(prompt, {});
    require(resources.reuseCompositeState(existing.state->kvBlock(), false),
            "shared ordinary boundary could not reuse its checkpoint");
  }
  h.runUntilIdle();
  const std::vector<uint32_t> prefix(
      prompt.begin(), prompt.begin() + kPrefillCheckpointTokens + 1);
  // Beside the promoted state: the replay state and the last checkpoint.
  require(resources.snapshot().stateCache.entries == 3 &&
              resources.snapshot().stateCache.checkpointEntries == 1 &&
              resources.lookup(prefix, {}).resumeBoundary() ==
                  kPrefillCheckpointTokens,
          "old rolling handle deleted a state promoted by another request");
}

// With room for it, the next checkpoint takes buffers of its own before its
// command, beside the lane's checkpoint, and its command captures it; the
// lane's checkpoint retires once the next one is published.
void testCheckpointRetiresOnceItsSuccessorIsPublished() {
  test::EngineHarness h({.pages = 1024, .engine = {.prefillCheckpointTokens = 4096},
                         .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;
  engine.submit(request(430, std::vector<uint32_t>(25001, 23)));
  runUntilCheckpoint(h, 1);
  executor.reservationObserver = [&] {
    require(resources.snapshot().stateCache.checkpointEntries == 1 &&
                resources.snapshot().stateCache.checkpointRetirements == 0,
            "the next checkpoint's buffers retired the lane's checkpoint before its command");
  };
  runUntilCheckpoint(h, 2);
  require(capturedStates(executor, 430) ==
                  std::vector<std::pair<uint32_t, uint64_t>>{{4096, 4096}, {8192, 8192}} &&
              executor.snapshots == 0 && engine.snapshot().captureCuts == 0,
          "the next checkpoint was not captured in its command");
  require(resources.snapshot().stateCache.entries == 1 &&
              resources.snapshot().stateCache.evictions == 0 &&
              resources.snapshot().stateCache.checkpointRetirements == 1 &&
              engine.snapshot().checkpointPublicationFailures == 0,
          "the lane's checkpoint did not retire once the next one was published");
  engine.cancel(430, 0.0);
  h.runUntilIdle();
}

// A command that captures the lane's next checkpoint and is cancelled, expires or
// fails publishes nothing and leaves the lane its checkpoint, even with memory
// full; a retry resumes there.
void testInterruptedCommandKeepsTheLanesCheckpoint() {
  enum class End { Cancelled, Expired, Failed };
  for (const bool full : {false, true}) {
    for (const End end : {End::Cancelled, End::Expired, End::Failed}) {
      test::EngineHarness h({.pages = 1024, .engine = {.prefillCheckpointTokens = 4096},
                             .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
      engine::Cache &resources = h.cache;
      Executor &executor = h.model;
      Events &events = h.events;
      engine::Engine &engine = h.engine;
      bool memoryFull = false;
      executor.reservationRoom = [&] {
        if (*executor.evictedStateBytes >= 64) {
          *executor.evictedStateBytes -= 64;
          return true;
        }
        return !memoryFull;
      };
      // Checkpoints at 4096, 8192 and 12288: the command [6144, 8192)
      // captures the one at 8192.
      const std::vector<uint32_t> prompt(18001, 24);
      auto first = request(1, prompt);
      first.deadlineMilliseconds = 1'000;
      engine.submit(std::move(first));
      double now = 1;
      tickUntil(h, now,
                [&] {
                  return executor.requests.contains(1) &&
                         executor.requests.at(1).position == 6144 && !engine.commandInFlight();
                },
                "the request did not reach the command before its next checkpoint");
      memoryFull = full;
      if (full)
        *executor.evictedStateBytes = 0;
      executor.holdPrefillUntil = std::make_shared<std::atomic<bool>>(false);
      if (end == End::Failed)
        executor.nonFinitePrefills.insert(1);
      require(tickAt(h, now++) && engine.commandInFlight() &&
                  engine.snapshot().checkpointPublications == 1 &&
                  resources.snapshot().stateCache.checkpointEntries == 1,
              "the command took the lane's checkpoint before it ran");
      if (end == End::Cancelled)
        engine.cancel(1, 0.0);
      if (end == End::Expired)
        static_cast<void>(tickAt(h, now = 1'000));
      *executor.holdPrefillUntil = true;
      tickUntil(h, now, [&] { return idle(engine); }, "the request did not end");
      require(end == End::Cancelled
                  ? engine.snapshot().cancelled == 1
                  : events.failures == std::vector<std::string>{end == End::Expired
                                                                    ? "deadline_exceeded"
                                                                    : "model_result_invalid"},
              "the request did not end as its command did");
      require(engine.snapshot().checkpointPublications == 1 &&
                  resources.snapshot().stateCache.checkpointRetirements == 0 &&
                  resources.snapshot().stateCache.evictions == 0 &&
                  resources.lookup(prompt, {}).resumeBoundary() == 4096,
              "an interrupted command cost the lane its checkpoint");
      executor.holdPrefillUntil.reset();
      executor.nonFinitePrefills.clear();
      const uint32_t completed = events.completedCount;
      engine.submit(request(2, prompt));
      tickUntil(h, now, [&] { return idle(engine); }, "the retry did not finish");
      require(events.starts.back() == 4096 && events.completedCount == completed + 1,
              "the retry did not resume from the lane's checkpoint");
    }
  }
}

// With memory full, a junction, checkpoint or replay point refused buffers before
// its command takes no room a reclaim could make of the lane's checkpoint: the
// command ends at its boundary and the state then takes the checkpoint's buffers.
// No other state goes, and a cancel there leaves the checkpoint.
void testRefusedStateTakesTheCheckpointAfterItsCommand() {
  enum class Kind { Junction, Checkpoint, ReplayPoint };
  for (const Kind kind : {Kind::Junction, Kind::Checkpoint, Kind::ReplayPoint}) {
    for (const bool cancelled : {false, true}) {
      test::EngineHarness h({.pages = 1024, .engine = {.prefillCheckpointTokens = 4096},
                             .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
      engine::Cache &resources = h.cache;
      Executor &executor = h.model;
      Events &events = h.events;
      engine::Engine &engine = h.engine;
      bool memoryFull = false;
      executor.reservationRoom = [&] {
        if (*executor.evictedStateBytes >= 64) {
          *executor.evictedStateBytes -= 64;
          return true;
        }
        return !memoryFull;
      };
      // States a reclaim could take: another conversation's checkpoint, the
      // state the prompt resumes from at 64 and, for the junction, the state
      // of the conversation that leaves the prompt at 6016.
      const std::vector<uint32_t> other(25001, 41);
      engine.submit(request(1, other));
      runUntilCheckpoint(h, 1);
      engine.cancel(1, 0.0);
      h.runUntilIdle();
      // Resuming at 64, the prompt's commands end at 2112, 4160, 6208 and
      // 8256: the checkpoint at 4096 lies in the second, and the junction at
      // 6016, the checkpoint at 8192 or the replay point at 6976 in the next.
      const uint32_t length =
          kind == Kind::Junction ? 8001 : kind == Kind::Checkpoint ? 12001 : 7001;
      const uint32_t boundary =
          kind == Kind::Junction ? 6016 : kind == Kind::Checkpoint ? 8192 : 6976;
      const uint32_t start = kind == Kind::Junction ? 4160 : 6208;
      std::vector<uint32_t> prompt(length);
      std::iota(prompt.begin(), prompt.end(), 1);
      const std::vector<uint32_t> resumed(prompt.begin(), prompt.begin() + 65);
      engine.submit(request(2, resumed));
      h.runUntilIdle();
      std::vector<uint32_t> branch(prompt.begin(), prompt.begin() + 6016);
      branch.resize(6016 + KvCache::pageTokens, 0);
      if (kind == Kind::Junction) {
        resources.beginRequest(999);
        require(resources.ensureTokens(999, branch.size()).granted(),
                "junction fixture could not allocate its KV prefix");
        resources.publishCompositeState(
            test::publishBlocks(resources, 999, branch, static_cast<uint32_t>(branch.size())),
            std::make_shared<State>(), false);
        resources.endRequest(999);
      }
      engine.submit(request(3, prompt));
      double now = 100;
      tickUntil(h, now,
                [&] {
                  return executor.requests.contains(3) &&
                         executor.requests.at(3).position == start &&
                         !engine.commandInFlight();
                },
                "the prompt did not reach the command of its state");
      require(events.starts.back() == 64 &&
                  capturedStates(executor, 3) ==
                      std::vector<std::pair<uint32_t, uint64_t>>{{4096, 4160}} &&
                  resources.probe(prompt, {}).cachedTokens() == 4096,
              "fixture did not leave the lane its checkpoint at 4096");
      // Memory fills: the idle buffers in the pool went back to the host.
      memoryFull = true;
      *executor.evictedStateBytes = 0;
      if (cancelled)
        executor.holdPrefillUntil = std::make_shared<std::atomic<bool>>(false);
      require(tickAt(h, now++) && executor.requests.at(3).position == boundary &&
                  engine.snapshot().captureCuts == 1 &&
                  capturedStates(executor, 3).size() == 1 &&
                  resources.snapshot().stateCache.checkpointRetirements == 0 &&
                  resources.probe(prompt, {}).cachedTokens() == 4096,
              "the refused state did not end its command, or took the lane's checkpoint");
      std::vector<uint32_t> pastBranch = branch;
      pastBranch.push_back(0);
      const auto cached = [&] {
        return resources.probe(other, {}).cachedTokens() == 4096 &&
               resources.probe(resumed, {}).cachedTokens() == 64 &&
               (kind != Kind::Junction ||
                resources.probe(pastBranch, {}).cachedTokens() == branch.size()) &&
               resources.snapshot().stateCache.evictions == 0;
      };
      if (cancelled) {
        engine.cancel(3, 0.0);
        *executor.holdPrefillUntil = true;
        tickUntil(h, now, [&] { return idle(engine); }, "the request did not end");
        require(executor.snapshots == 0 &&
                    resources.snapshot().stateCache.checkpointRetirements == 0 &&
                    resources.probe(prompt, {}).cachedTokens() == 4096 && cached(),
                "a cancelled command cost the lane its checkpoint or another state");
        continue;
      }
      tickUntil(h, now, [&] { return !engine.commandInFlight(); },
                "the command did not complete");
      require(executor.snapshots == 1 &&
                  resources.snapshot().stateCache.checkpointRetirements == 1 &&
                  resources.probe(prompt, {}).cachedTokens() == boundary && cached(),
              "the state was not taken in the lane's checkpoint's buffers after its command");
      const auto counters = engine.snapshot();
      require((kind == Kind::Junction ? counters.junctionMaterializations
               : kind == Kind::Checkpoint ? counters.checkpointPublications - 2
                                          : counters.replayStatePublications - 1) == 1 &&
                  counters.recycledStatePublications == 0,
              "the state was not published");
      memoryFull = false;
      tickUntil(h, now, [&] { return idle(engine); }, "the request did not finish");
      // Reported complete: the cancelled conversation and both prompts.
      require(events.completedCount == 3 && events.failedCount == 0, "a request failed");
    }
  }
}

// A junction is an ordinary state: publishing one retires the lane's
// earlier progress point. Past it, the replay state finds no checkpoint of
// the lane's to keep.
void testJunctionRetiresEarlierProgressPoint() {
  test::EngineHarness h({.pages = 1024, .engine = {.prefillCheckpointTokens = 4096},
                         .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(20001, 29);
  // Another conversation leaves the prompt at 18432 and goes on to a state
  // of its own: the request plans a junction at that branch point, past its
  // checkpoint at 16384.
  std::vector<uint32_t> branch(prompt.begin(), prompt.begin() + 18432);
  branch.resize(18432 + KvCache::pageTokens, 30);
  resources.beginRequest(470);
  require(resources.ensureTokens(470, branch.size()).granted(),
          "junction fixture could not allocate its KV prefix");
  resources.publishCompositeState(
      test::publishBlocks(resources, 470, branch, static_cast<uint32_t>(branch.size())),
      std::make_shared<State>(), false);
  resources.endRequest(470);
  engine.submit(request(471, prompt));
  double now = 1;
  tickUntil(h, now, [&] { return engine.snapshot().junctionMaterializations == 1; },
            "the request did not publish its junction");
  require(engine.snapshot().checkpointPublications == 4 &&
              resources.snapshot().stateCache.checkpointEntries == 0 &&
              resources.snapshot().stateCache.entries == 2,
          "the junction left a superseded progress checkpoint resident");
  h.runUntilIdle();
  require(resources.snapshot().stateCache.entries == 3 &&
              resources.lookup(prompt, {}).resumeBoundary() == 20000,
          "the request did not publish its replay state after the junction");
}

// Conversations sharing a long system prompt: the second resumes from the
// first's kept last checkpoint, pins a junction where they part, which retires
// that checkpoint, and the third resumes at the junction.
void testSecondConversationResumesFromTheLastCheckpoint() {
  test::EngineHarness h({.pages = 1024, .engine = {.prefillCheckpointTokens = 4096},
                         .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  // A 12000-token system prompt, then 201 tokens of the conversation's own:
  // checkpoints at 4096 and 8192, the replay state at 12192.
  std::vector<uint32_t> system(12000);
  std::iota(system.begin(), system.end(), 1);
  const auto conversation = [&](uint32_t first) {
    std::vector<uint32_t> prompt = system;
    prompt.resize(system.size() + 201);
    std::iota(prompt.begin() + system.size(), prompt.end(), first);
    return prompt;
  };
  engine.submit(request(1, conversation(100'000)));
  h.runUntilIdle();
  auto counters = engine.snapshot();
  require(counters.checkpointPublications == 2 &&
              counters.resources.stateCache.checkpointRetirements == 1 &&
              counters.resources.stateCache.checkpointEntries == 1 &&
              counters.resources.stateCache.checkpointBytes == 64 &&
              counters.resources.stateCache.entries == 2,
          "the first conversation did not keep its last checkpoint");
  // Only the last stays: a prompt that leaves the system prompt before 8192
  // finds no state.
  std::vector<uint32_t> early(system.begin(), system.begin() + 6000);
  early.resize(6100, 7);
  require(resources.probe(early, {}).cachedTokens() == 0,
          "a checkpoint outlived the one that replaced it");

  const uint32_t computed = executor.prefillRows;
  engine.submit(request(2, conversation(200'000)));
  h.runUntilIdle();
  counters = engine.snapshot();
  require(events.starts.back() == 8192 && executor.restored == 8192 &&
              executor.prefillRows - computed == 12201 - 8192 &&
              counters.junctionMaterializations == 1,
          "the second conversation did not resume from the kept checkpoint");
  require(counters.resources.stateCache.checkpointEntries == 0 &&
              counters.resources.stateCache.checkpointRetirements == 2 &&
              counters.resources.stateCache.entries == 3,
          "the junction did not retire the checkpoint it supersedes");

  const uint32_t restored = executor.restored;
  engine.submit(request(3, conversation(300'000)));
  h.runUntilIdle();
  require(events.starts.back() == 12000 && executor.restored == restored + 12000 &&
              events.completedCount == 3 && events.failedCount == 0,
          "the third conversation did not resume from the junction");
}

// A prompt that shares less than one checkpoint interval with a cached one
// finds no checkpoint below where they part, and one shorter than an
// interval plans none: such a request starts from the start and keeps no
// checkpoint.
void testShortSharedPrefixFindsAndKeepsNoCheckpoint() {
  test::EngineHarness h({.pages = 1024, .engine = {.prefillCheckpointTokens = 4096},
                         .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  // Checkpoints at 4096 and 8192; the one at 8192 stays.
  std::vector<uint32_t> cached(12201);
  std::iota(cached.begin(), cached.end(), 1);
  engine.submit(request(1, cached));
  h.runUntilIdle();
  std::vector<uint32_t> shorter(cached.begin(), cached.begin() + 3000);
  shorter.resize(4001, 7);
  engine.submit(request(2, shorter));
  h.runUntilIdle();
  const auto counters = engine.snapshot();
  require(events.starts.back() == 0 && counters.checkpointPublications == 2 &&
              counters.resources.stateCache.checkpointEntries == 1 &&
              events.completedCount == 2 && events.failedCount == 0,
          "a short prompt resumed from or kept a checkpoint");
}

// The checkpoint a prompt keeps is as disposable as any: reclaim takes it
// before an older ordinary state, and a later publication that finds no room
// recycles it rather than an ordinary state, and is published.
void testKeptCheckpointGoesFirstUnderPressure() {
  GovernedHost host;
  test::EngineHarness h({.pages = 1024,
                         .engine = host.connect({}),
                         .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> hot(65, 27);
  engine.submit(request(1, hot));
  h.runUntilIdle();
  // Each keeps its checkpoint at 8192 beside its replay state at 12192.
  const auto keep = [&](uint64_t id, uint32_t token) {
    const std::vector<uint32_t> prompt(12201, token);
    engine.submit(request(id, prompt));
    h.runUntilIdle();
    require(resources.snapshot().stateCache.checkpointEntries == 1,
            "the prompt did not keep its last checkpoint");
    return prompt;
  };
  const std::vector<uint32_t> first = keep(2, 28);
  require(test::evictStep(resources).gave() &&
              resources.snapshot().stateCache.checkpointEvictions == 1 &&
              resources.snapshot().stateCache.entries == 2 &&
              resources.lookup(hot, {}).resumeBoundary() == 64 &&
              resources.lookup(first, {}).resumeBoundary() == 12192,
          "reclaim took an ordinary state before the kept checkpoint");

  const std::vector<uint32_t> second = keep(3, 29);
  // While the engine may not grow, a state's buffers take no free pages: the
  // next replay point, refused them once, recycles a state.
  host.pause(true);
  executor.deniedReservations = 1;
  const std::vector<uint32_t> next(65, 30);
  engine.submit(request(4, next));
  h.runUntilIdle();
  const auto counters = engine.snapshot();
  require(counters.recycledStatePublications == 1 &&
              counters.replayStatePublicationFailures == 0 &&
              counters.resources.stateCache.checkpointEvictions == 2 &&
              counters.resources.stateCache.checkpointEntries == 0 &&
              counters.resources.stateCache.entries == 4 &&
              resources.lookup(hot, {}).resumeBoundary() == 64 &&
              resources.lookup(first, {}).resumeBoundary() == 12192 &&
              resources.lookup(second, {}).resumeBoundary() == 12192 &&
              resources.lookup(next, {}).resumeBoundary() == 64,
          "a publication without room took an ordinary state before the kept checkpoint");
}

// Two lanes holding one checkpoint at 4096 as their recovery point: the first's
// next checkpoint retires it only once the second's replay point is published;
// refused, it stays the second's recovery point.
void testSharedCheckpointSurvivesPeerReplayPoint() {
  for (const bool refused : {false, true}) {
    test::EngineHarness h({.pages = 2048, .engine = {.prefillCheckpointTokens = 4096},
                           .shape = [](Executor &shape) { shape.maximumLanes = 2; }});
    engine::Cache &resources = h.cache;
    Executor &executor = h.model;
    Events &events = h.events;
    engine::Engine &engine = h.engine;
    executor.decodeFinishes = false;
    // Checkpoints at 4096 and 8192, the replay state at 12192.
    std::vector<uint32_t> first(12201);
    std::iota(first.begin(), first.end(), 1);
    engine.submit(request(1, first));
    runUntilCheckpoint(h, 1);
    // The second follows the first to 6000, and its replay point lands at
    // 6176: no state the first plans lies in what they share past 4096, so
    // it does not wait for the first.
    std::vector<uint32_t> second(first.begin(), first.begin() + 6000);
    second.resize(6201, 0);
    EngineRequest decoding = request(2, second);
    decoding.maxNewTokens = 1000;
    // A lookup holds the shared checkpoint while the second's replay point
    // is refused, so that the refusal cannot recycle it.
    std::optional<CacheLookup> held;
    if (refused) {
      held = resources.lookup(first, {});
      executor.denyReservationAt = 6176;
    }
    engine.submit(std::move(decoding));
    double now = 200;
    tickUntil(h, now,
              [&] {
                const auto counters = engine.snapshot();
                return counters.replayStatePublications +
                           counters.replayStatePublicationFailures ==
                       1;
              },
              "the second lane did not reach its replay point");
    require(events.starts.back() == 4096 &&
                engine.snapshot().replayStatePublicationFailures == (refused ? 1U : 0U) &&
                engine.snapshot().checkpointPublications == 1 &&
                resources.probe(first, {}).cachedTokens() == 4096,
            "the second lane's replay point retired the first lane's recovery point");
    held.reset();
    executor.denyReservationAt.reset();
    tickUntil(h, now, [&] { return engine.snapshot().checkpointPublications == 2; },
              "the first lane did not reach its next checkpoint");
    // Refused, the second lane still resumes from the shared checkpoint;
    // otherwise its replay point does, and the first's own progress replaced
    // the shared one.
    require(resources.probe(second, {}).cachedTokens() == (refused ? 4096U : 6176U) &&
                resources.snapshot().stateCache.checkpointEntries == (refused ? 2U : 1U),
            "the first lane's next checkpoint retired the second lane's recovery point");
    executor.decodeFinishes = true;
    tickUntil(h, now, [&] { return idle(engine); }, "the lanes did not finish");
    const auto counters = engine.snapshot();
    require(events.completedCount == 2 && events.failedCount == 0 &&
                counters.resources.activeRequests == 0 &&
                counters.resources.stateCache.pinned == 0 &&
                counters.resources.stateCache.inUse == 0 &&
                counters.resources.stateCache.entries == 3 &&
                counters.resources.stateCache.checkpointEntries == (refused ? 2U : 1U) &&
                resources.probe(first, {}).cachedTokens() == 12192,
            "the lanes did not both finish, or left something behind");
  }
}

// With memory full, a replay point refused buffers of its own takes its lane's
// checkpoint's, not the other lane's older checkpoint; with room, both stay.
void testReplayPointWithoutRoomTakesItsOwnCheckpoint() {
  for (const bool full : {true, false}) {
    GovernedHost host;
    test::EngineHarness h({.pages = 4096,
                           .engine = host.connect({}),
                           .shape = [](Executor &shape) { shape.maximumLanes = 2; }});
    engine::Cache &resources = h.cache;
    Executor &executor = h.model;
    engine::Engine &engine = h.engine;
    bool memoryFull = false;
    executor.reservationRoom = [&] {
      if (*executor.evictedStateBytes >= 64) {
        *executor.evictedStateBytes -= 64;
        return true;
      }
      return !memoryFull;
    };
    // Checkpoints at 4096 and 8192, the replay state at 12192; the other
    // prompt checkpoints every 4096 tokens until it ends.
    std::vector<uint32_t> prompt(12201);
    std::iota(prompt.begin(), prompt.end(), 1'000'000);
    std::vector<uint32_t> other(40001);
    std::iota(other.begin(), other.end(), 1);
    // Leaves the prompt past its checkpoint at 8192.
    std::vector<uint32_t> branch(prompt.begin(), prompt.begin() + 9000);
    branch.resize(9100, 7);
    engine.submit(request(2, other));
    double now = 1;
    tickUntil(h, now, [&] { return engine.snapshot().checkpointPublications == 1; },
              "the other lane did not publish its first checkpoint");
    engine.submit(request(1, prompt));
    // Its commands up to the replay point capture no other state.
    tickUntil(h, now, [&] { return resources.probe(branch, {}).cachedTokens() == 8192; },
              "the lane did not publish its checkpoint at 8192");
    require(resources.probe(other, {}).cachedTokens() == 4096,
            "fixture did not leave each lane its checkpoint");
    host.pause(true);
    memoryFull = full;
    // Memory fills: the idle buffers the retired checkpoint at 4096 left in
    // the pool went back to the host.
    if (full)
      *executor.evictedStateBytes = 0;
    tickUntil(h, now,
              [&] {
                const auto counters = engine.snapshot();
                return counters.replayStatePublications +
                           counters.replayStatePublicationFailures ==
                       1;
              },
              "the lane did not reach its replay point");
    require(engine.snapshot().replayStatePublications == 1 &&
                resources.snapshot().stateCache.checkpointEvictions == 0 &&
                resources.probe(prompt, {}).cachedTokens() == 12192 &&
                resources.probe(other, {}).cachedTokens() == 4096,
            "the replay point took the other lane's recovery point");
    require(resources.probe(branch, {}).cachedTokens() == (full ? 0U : 8192U),
            full ? "a replay point refused room kept its checkpoint"
                 : "a replay point with room retired its checkpoint");
    engine.cancel(2, 0.0);
    tickUntil(h, now, [&] { return idle(engine); }, "the lanes did not end");
  }
}

// The cache loses the deepest state on the prompt's chain.
void dropDeepestState(engine::Cache &cache, const std::vector<uint32_t> &prompt) {
  CacheLookup lookup = cache.lookup(prompt, {});
  require(lookup.state.has_value(), "the prompt's chain holds no state");
  const uint64_t block = lookup.state->kvBlock();
  lookup = {};
  cache.invalidateState(block);
}

// A Background lane decodes `history` tokens past its prompt, and a Normal
// request the host refuses memory beside it then takes its lane; the lane's
// prompt replay point is lost while it waits, so it resumes from the
// checkpoint before it.
void suspendWithoutTheReplayPoint(test::EngineHarness &h, double &now, const std::vector<uint32_t> &prompt,
                                  uint32_t history) {
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  // Its decode captures no state (Model::capturesInDecode), so the deepest
  // state it holds is its replay point.
  executor.decodeStateCaptures = false;
  executor.beginAllocationFailure = metal::AllocationFailure::HostPressure;
  executor.beginGrowthBlocked = [&executor] {
    return executor.lastBeginId == 2 && executor.requests.at(1).resident;
  };
  auto background = request(1, prompt);
  background.priority = RequestPriority::Background;
  background.maxNewTokens = 10'000;
  engine.submit(std::move(background));
  tickUntil(h, now, [&] { return events.outputs[1].size() == history; }, "the lane did not decode its history");
  engine.submit(request(2, std::vector<uint32_t>(65, 2)));
  tickUntil(h, now, [&] { return executor.suspensions == 1; }, "the Normal request did not take the lane");
  dropDeepestState(h.cache, prompt);
}

// A resumed lane's command that captures its replay point and the end of its
// generated history past it keeps the checkpoint it resumed from cached beside
// both: the state past the replay point takes no checkpoint's buffers.
void testStatePastTheReplayPointKeepsTheCheckpoint() {
  test::EngineHarness h({.pages = 1024, .engine = {.prefillCheckpointTokens = 4096},
                         .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  engine::Engine &engine = h.engine;
  executor.decodeFinishes = false;
  // Checkpoints at 4096 and 8192, the replay point at 12192. A history of 64
  // tokens ends at 12256: the lane resumes from 8192, and its command
  // [10240, 12265) captures both.
  std::vector<uint32_t> prompt(12201);
  std::iota(prompt.begin(), prompt.end(), 1);
  double now = 1;
  suspendWithoutTheReplayPoint(h, now, prompt, 64);
  tickUntil(h, now,
            [&] { return executor.prefillChunks.at(1) == 8 && !engine.commandInFlight(); },
            "the resumed lane did not reach its history's end");
  std::vector<uint32_t> branch(prompt.begin(), prompt.begin() + 9000);
  branch.resize(9100, 0);
  require(executor.restored == 8192 &&
              capturedStates(executor, 1) == std::vector<std::pair<uint32_t, uint64_t>>{
                                                 {4096, 4096},
                                                 {8192, 8192},
                                                 {12192, 12201},
                                                 {12192, 12265},
                                                 {12256, 12265}} &&
              engine.snapshot().checkpointPublications == 3,
          "the resumed lane did not capture its replay point and its history's end");
  require(resources.probe(branch, {}).cachedTokens() == 8192 &&
              resources.snapshot().stateCache.checkpointEntries == 2,
          "a state past the replay point retired the checkpoint the replay point keeps");
  executor.decodeFinishes = true;
  tickUntil(h, now, [&] { return idle(engine); }, "the lane did not finish");
}

// The prompt's replay point keeps the checkpoint before it beside buffers of
// its own; refused them, it takes that checkpoint's rather than another
// conversation's state, also when its own command captures the checkpoint.
void testReplayPointWithoutRoomTakesTheCheckpointItsCommandCaptures() {
  GovernedHost host;
  test::EngineHarness h({.pages = 1024,
                         .engine = host.connect({.prefillCheckpointTokens = 3072}),
                         .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  executor.decodeFinishes = false;
  executor.decodeTokens = 8;
  bool memoryFull = false;
  executor.reservationRoom = [&] {
    if (*executor.evictedStateBytes >= 64) {
      *executor.evictedStateBytes -= 64;
      return true;
    }
    return !memoryFull;
  };
  // A checkpoint at 3072, the replay point at 6656. A history of 1600 tokens
  // ends at 8256: the lane resumes from 3072, and its command [5120, 7168)
  // captures its checkpoint at 6144 and the replay point.
  std::vector<uint32_t> prompt(6657);
  std::iota(prompt.begin(), prompt.end(), 1);
  double now = 1;
  suspendWithoutTheReplayPoint(h, now, prompt, 1600);
  tickUntil(h, now, [&] { return events.usage.contains(2); },
            "the Normal request did not finish");
  // Memory fills: a state's buffers come only from a state the cache lets
  // go, and while the engine may not grow, from no free pages. One state's
  // buffers are idle in the pool, and the checkpoint takes them.
  host.pause(true);
  memoryFull = true;
  *executor.evictedStateBytes = 64;
  const uint64_t evictions = resources.snapshot().stateCache.evictions;
  tickUntil(h, now,
            [&] { return executor.prefillChunks.at(1) == 6 && !engine.commandInFlight(); },
            "the resumed lane did not reach its replay point");
  const auto counters = engine.snapshot();
  require(executor.restored == 3072 &&
              capturedStates(executor, 1).back() == std::pair<uint32_t, uint64_t>{6656, 7168} &&
              counters.replayStatePublications == 3 && counters.checkpointPublications == 1 &&
              counters.resources.stateCache.evictions == evictions &&
              resources.probe(std::vector<uint32_t>(65, 2), {}).cachedTokens() == 64 &&
              resources.probe(prompt, {}).cachedTokens() == 6656,
          "the replay point refused room recycled another conversation's state");
  host.pause(false);
  memoryFull = false;
  executor.decodeFinishes = true;
  tickUntil(h, now, [&] { return idle(engine); }, "the lane did not finish");
  require(events.completedCount == 2 && events.failedCount == 0, "a request failed");
}

void testShortSuffixContinuesCheckpointDraftState() {
  test::EngineHarness h({.pages = 1024, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> prompt(18001, 30);
  engine.submit(request(480, prompt));
  runUntilCheckpoint(h, 1);
  engine.cancel(480, 0.0);
  h.runUntilIdle();
  std::vector<uint32_t> shorter(
      prompt.begin(), prompt.begin() + kPrefillCheckpointTokens + 209);
  engine.submit(request(481, shorter));
  h.runUntilIdle();
  require(executor.plans.at(480).selectScanPerRun && executor.plans.at(481).selectScanPerRun,
          "cold and restored prompts must both choose the scan between saved states");
  require(events.starts.back() == kPrefillCheckpointTokens &&
              executor.restoredDraft &&
              draftContextRows(executor.plans.at(481)) == 209 &&
              executor.plans.at(481).restoresDraftState,
          "short checkpoint suffix discarded or rebuilt its restored draft window");
}

void testDefaultCheckpointRestoresLatestCommittedPrefix() {
  test::EngineHarness h({.pages = 2048, .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  engine::Cache &resources = h.cache;
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  const std::vector<uint32_t> donor(32769, 61);
  engine.submit(request(600, donor));
  for (uint32_t step = 0; step < 128; ++step) {
    static_cast<void>(tickAt(h, step + 1));
    if (!engine.commandInFlight() &&
        executor.requests.at(600).position == 22528)
      break;
  }
  const auto committed = engine.snapshot();
  require(!engine.commandInFlight() && executor.prefillRows == 22528 &&
              executor.requests.at(600).position == 22528 &&
              committed.resources.pool.pagesPrefix == 22528 / KvCache::pageTokens,
          "fixture did not commit 22528 prompt tokens before cancellation");
  require(committed.checkpointPublications == 5 &&
              committed.checkpointPublicationFailures == 0 &&
              committed.resources.stateCache.entries == 1 &&
              committed.resources.stateCache.checkpointEntries == 1 &&
              committed.resources.stateCache.checkpointRetirements == 4,
          "default checkpoints accumulated or lost temporary states");
  {
    const auto lookup = resources.lookup(donor, {});
    require(lookup.kvBoundary == 22528 && lookup.resumeBoundary() == 20480,
            "completed KV tail did not retain its preceding 4K checkpoint");
  }
  engine.cancel(600, 0.0);
  h.runUntilIdle();
  require(engine.snapshot().cancelled == 1 &&
              resources.snapshot().stateCache.checkpointEntries == 1,
          "cancellation removed its completed recovery point");

  std::vector<uint32_t> branch(donor.begin(), donor.begin() + 22529);
  branch.back() = 62;
  engine.submit(request(601, branch));
  h.runUntilIdle();
  const auto finished = engine.snapshot();
  require(events.startIds.back() == 601 &&
              events.starts.back() == 20480 &&
              executor.prefillRows - 22528 == 2049 &&
              finished.completed == 1 && finished.cancelled == 1 &&
              events.failedCount == 0,
          "branch replayed before its latest checkpoint or failed completion");
  // The checkpoint the branch resumed from is its prompt's last: it stays
  // beside the replay state.
  require(finished.checkpointPublications == 5 &&
              finished.replayStatePublications == 1 &&
              finished.resources.stateCache.entries == 2 &&
              finished.resources.stateCache.checkpointEntries == 1 &&
              finished.resources.stateCache.checkpointRetirements == 4 &&
              resources.lookup(branch, {}).resumeBoundary() == 22528,
          "branch completion did not keep its last checkpoint beside its replay state");
}

// A checkpoint costs a cached state, its capture and its draft window, so
// none is planned within one prefill chunk of where a request resumes or of
// its replay boundary: not for a follow-up resuming at 2976 whose replay
// boundary is 4192, nor for one resuming at 4064.
void testCheckpointsSkipNearResumeAndReplayBoundaries() {
  test::EngineHarness h({.pages = 1024, .engine = {.prefillCheckpointTokens = 4096},
                         .shape = [](Executor &shape) { shape.maximumLanes = 1; }});
  Executor &executor = h.model;
  Events &events = h.events;
  engine::Engine &engine = h.engine;
  const auto checkpointPlanned = [&](uint64_t id) {
    const auto &boundaries = executor.plans.at(id).boundaries;
    return std::any_of(boundaries.begin(), boundaries.end(),
                       [](const DraftBoundaryPlan &boundary) {
                         return boundary.boundary == 4096;
                       });
  };
  std::vector<uint32_t> prompt(3009);
  std::iota(prompt.begin(), prompt.end(), 1);
  EngineRequest first = request(1, prompt);
  // Its replay point lands at 2976, before the generation prompt.
  first.generationPromptTokens = 7;
  engine.submit(std::move(first));
  h.runUntilIdle();
  const uint32_t reservations = executor.reservations;
  prompt.resize(3002);
  prompt.resize(4201, 500);
  engine.submit(request(2, prompt));
  h.runUntilIdle();
  require(events.starts.back() == 2976 &&
              !checkpointPlanned(2) && engine.snapshot().checkpointPublications == 0 &&
              executor.reservations == reservations + 1,
          "a follow-up checkpointed within a chunk of its resume point or replay boundary");

  std::vector<uint32_t> resumed(4065);
  std::iota(resumed.begin(), resumed.end(), 10'000);
  engine.submit(request(3, resumed));
  h.runUntilIdle();
  resumed.resize(8193, 600);
  engine.submit(request(4, resumed));
  h.runUntilIdle();
  require(events.starts.back() == 4064 &&
              !checkpointPlanned(4) && engine.snapshot().checkpointPublications == 0,
          "a request checkpointed within a chunk of the state it resumed from");
}

// A streamed request swaps shared pages for the donor's at command ends.
// The restored request must do so at the same depth as the control, even
// when its first group has one fewer chunk.
void testMidpointStreamedGroups() {
  for (const uint32_t length : {17039u, 19029u}) {
    for (const bool enabled : {false, true}) {
      GovernedHost host;
      host.setPressure(MemoryPressure::Normal);
      const auto config = host.connect({.prefillCheckpointTokens = 4096,
                                        .midpointPairBytes = enabled ? 2 * State().bytes() : 0});
      test::EngineHarness h({.pages = 2048, .engine = config, .shape = test::commandShape(8192, 3, true)});
      std::vector<uint32_t> prompt(17039, 17);
      h.engine.submit(h.request(1, prompt));
      h.runUntilIdle();
      prompt.resize(length, 17);
      prompt[8771] = 18;
      h.engine.submit(h.request(2, prompt));
      h.runUntilIdle();
      const auto start = enabled ? 8192u : 0u;
      require(h.events.starts.back() == start && h.events.completedCount == 2 && !h.events.failedCount &&
                  h.engine.snapshot().deduplicatedKvTokens == 8768 - start,
              "the streamed edit did not resume and deduplicate the expected rows");
      std::vector<uint32_t> ends;
      auto at = start;
      for (const auto &command : h.commands())
        if (command.kind == WorkKind::Prefill && !command.pass && command.lanes.front() == 2)
          ends.push_back(at += command.rows.front());
      std::vector<uint32_t> expected = length == 17039 ? std::vector{6144u, 12288u, length}
                                                       : std::vector{8192u, 14336u, length};
      if (enabled) expected.erase(expected.begin());
      require(ends == expected, "midpoint restore shifted the command that swaps the branch's shared pages");
      prompt[8771] = 19;
      require(h.cache.probe(prompt, {}).cachedTokens() == 8768, "the edit failed to retain its junction");
    }
  }
}

// An extra checkpoint can skip only the prefix the isolated streamed
// reader would have run with full chunks from zero.
void testIsolatedMidpointAdmission() {
  enum class Case {
    Eligible, Origin, NewHead, EarlierState, WarmDonor, ShortReader, PeerDuringDonor, PeerBeforeReader,
    Paused, Resident, PausedResident, TwoChunks, ThreeChunks, DifferentInterval
  };
  for (const auto mode : {Case::Eligible, Case::Origin, Case::NewHead, Case::EarlierState, Case::WarmDonor,
                          Case::ShortReader, Case::PeerDuringDonor, Case::PeerBeforeReader, Case::Paused,
                          Case::Resident, Case::PausedResident, Case::TwoChunks, Case::ThreeChunks,
                          Case::DifferentInterval}) {
    GovernedHost host;
    host.setPressure(MemoryPressure::Normal);
    const bool resident = mode == Case::Resident || mode == Case::PausedResident;
    const uint32_t rows = resident ? 2048u : mode == Case::TwoChunks ? 4096u : mode == Case::ThreeChunks ? 6144u : 8192u;
    const auto config = host.connect({.prefillCheckpointTokens = mode == Case::DifferentInterval ? 3072u : 4096u,
                                      .midpointPairBytes = 2 * State().bytes()});
    test::EngineHarness h({.pages = 2048, .engine = config, .shape = test::commandShape(rows, 3, !resident)});
    const auto addAncestor = [&] {
      std::vector<uint32_t> prior(97, 17);
      prior.back() = 19;
      h.engine.submit(h.request(7, prior));
      h.runUntilIdle();
    };
    const auto transientPeer = [&] {
      h.engine.submit(h.request(8, std::vector<uint32_t>(65, 44)));
      h.engine.cancel(8, h.now());
    };
    if (mode == Case::WarmDonor)
      addAncestor();
    const std::vector<uint32_t> prompt(17039, 17);
    auto donor = h.request(1, prompt);
    if (mode == Case::Origin)
      donor.headTokens = 96;
    h.engine.submit(std::move(donor));
    if (mode == Case::PeerDuringDonor) {
      require(h.tick() && h.engine.commandInFlight(), "missing donor command");
      transientPeer();
    }
    if (mode == Case::Paused || mode == Case::PausedResident) {
      runUntilCheckpoint(h, 1);
      host.pause(true);
      runUntilCheckpoint(h, 2);
      host.pause(false);
    }
    h.runUntilIdle();
    std::vector<uint32_t> edit(mode == Case::ShortReader ? 8193 : 16481, 17);
    edit[mode == Case::ShortReader ? 8192 : 8771] = 18;
    const bool spare = mode == Case::Eligible || mode == Case::NewHead || mode == Case::EarlierState ||
                       mode == Case::ShortReader || mode == Case::PeerBeforeReader;
    const bool hasAncestor = mode == Case::Origin || mode == Case::EarlierState || mode == Case::WarmDonor;
    const uint32_t base = hasAncestor ? 96 : 0;
    require(h.cache.probe(edit, {}, 8192u).cachedTokens() == (spare ? 8192 : base), "wrong isolated donor eligibility");
    if (mode == Case::EarlierState)
      addAncestor();
    auto probe = h.cache.probe(edit, {});
    h.cache.refresh(probe, edit, {});
    require(probe.cachedTokens() == base && h.cache.lookup(edit, {}, &probe).resumeBoundary() == base &&
                h.cache.probe(prompt, {}, 0u).cachedTokens() == 17024,
            "a hidden midpoint obscured the original state or replay");
    auto reader = h.request(2, edit);
    if (mode == Case::Origin || mode == Case::NewHead)
      reader.headTokens = 96;
    h.engine.submit(std::move(reader));
    if (mode == Case::PeerBeforeReader)
      transientPeer();
    h.runUntilIdle();
    const uint32_t start = mode == Case::Eligible ? 8192 : base;
    require(h.events.starts.back() == start && !h.events.failedCount && !h.cache.snapshot().stateCache.pinned,
            "an ineligible reader restored the spare, or the eligible one lost it");
    if (mode == Case::Eligible || mode == Case::Origin || mode == Case::EarlierState) {
      std::vector<uint32_t> ends;
      auto at = start;
      for (const auto &command : h.commands())
        if (command.kind == WorkKind::Prefill && !command.pass && command.lanes.front() == 2)
          ends.push_back(at += command.rows.front());
      const auto expected = start == 8192 ? std::vector{12288u, 16481u} : std::vector{6240u, 12384u, 16481u};
      require(ends == expected, "an edit changed chunk origin or the donor KV swap");
    }
  }
}

// A 96-token replay added after the donor changes the chunk origin.
// A short edit recomputes 8192 from it. Its next request must use that
// new publication, even though the original spare has the same KV key.
void testIsolatedMidpointRecapture() {
  enum class Case { Recomputed, Pinned, Cancelled };
  for (const auto mode : {Case::Recomputed, Case::Pinned, Case::Cancelled}) {
    GovernedHost host;
    host.setPressure(MemoryPressure::Normal);
    const auto config = host.connect({.prefillCheckpointTokens = 4096, .midpointPairBytes = 2 * State().bytes()});
    test::EngineHarness h({.pages = 2048, .engine = config, .shape = test::commandShape(8192, 3, true)});
    h.engine.submit(h.request(1, std::vector<uint32_t>(17039, 17)));
    h.runUntilIdle();
    std::vector<uint32_t> edit(8193, 17);
    edit.back() = 18;
    auto pin = h.cache.lookup(edit, {}, nullptr, 8192u);
    require(pin.resumeBoundary() == 8192 && pin.midpointPublication, "the fixture lacks the spare");
    const auto block = pin.state->kvBlock();
    const auto original = h.cache.checkpointState(block);
    require(h.cache.isMidpoint(original), "the fixture promoted its midpoint early");
    if (mode != Case::Pinned)
      pin = {};
    std::vector<uint32_t> prior(97, 17);
    prior.back() = 19;
    h.engine.submit(h.request(2, prior));
    h.runUntilIdle();
    require(h.cache.isMidpoint(original) && h.cache.probe(edit, {}, 8192u).cachedTokens() == 96,
            "the earlier state did not take precedence over the spare");
    const auto before = h.engine.snapshot();
    h.engine.submit(h.request(3, edit));
    require(h.tick() && h.engine.commandInFlight() && h.events.starts.back() == 96,
            "the short edit failed to restore the earlier state");
    if (mode == Case::Cancelled)
      h.engine.cancel(3, h.now());
    h.runUntilIdle();
    pin = {};
    const auto after = h.engine.snapshot();
    require(!h.events.failedCount && !h.cache.snapshot().stateCache.pinned && !h.cache.snapshot().stateCache.inUse,
            "recapture failed a reader or leaked a lease");
    if (mode == Case::Recomputed) {
      auto next = h.cache.lookup(edit, {}, nullptr, 0u);
      require(next.resumeBoundary() == 8192 && !next.midpointPublication && !h.cache.currentPublication(original) &&
                  !h.cache.checkpointState(block) && after.replayStatePublications == before.replayStatePublications + 1,
              "a hidden midpoint was silently promoted in place of the recomputed replay");
    } else {
      const bool busy = mode != Case::Cancelled;
      require(h.cache.isMidpoint(original) &&
                  after.replayStatePublicationFailures == before.replayStatePublicationFailures + busy,
              "a busy spare or a cancelled reader changed the source publication");
    }
  }
}

// Admission pins only the selected midpoint. Making room for the lane
// can take both the rolling checkpoint and the replay point beneath it.
void testIsolatedMidpointReclaimDuringAdmission() {
  for (const uint32_t edit : {8192u, 8771u}) {
    GovernedHost host;
    host.setPressure(MemoryPressure::Normal);
    const auto config = host.connect({.prefillCheckpointTokens = 4096, .midpointPairBytes = 2 * State().bytes()});
    test::EngineHarness h({.pages = 2048, .engine = config, .shape = test::commandShape(8192, 3, true)});
    h.model.decodeStateCaptures = false;
    std::vector<uint32_t> prompt(17039, 17);
    h.engine.submit(h.request(1, prompt));
    h.runUntilIdle();
    prompt[edit] = 18;
    h.model.beginObserver = [&] {
      require(h.model.lastRestoredTokens == 8192 && h.cache.snapshot().stateCache.pinned == 1 &&
                  test::stateStep(h.cache).gave() && test::stateStep(h.cache).gave() &&
                  h.cache.snapshot().stateCache.entries == 1,
              "the reader did not keep its source while both deeper states were reclaimed");
    };
    h.engine.submit(h.request(2, prompt));
    h.runUntilIdle();
    std::vector<uint32_t> rows;
    for (const auto &command : h.commands())
      if (command.kind == WorkKind::Prefill && !command.pass && command.lanes.front() == 2)
        rows.push_back(command.rows.front());
    require(rows == std::vector{4096u, 4751u} && h.events.completedCount == 2 && !h.events.failedCount &&
                !h.cache.snapshot().stateCache.pinned && !h.cache.snapshot().stateCache.inUse,
            "admission reclaim shifted the first restored group or leaked its lease");
    prompt[edit] = 19;
    require(h.cache.probe(prompt, {}, 0u).cachedTokens() == edit / KvCache::pageTokens * KvCache::pageTokens,
            "admission reclaim suppressed the ordinary junction for the next edit");
  }
}

void testColdMidpointScheduler() {
  constexpr uint64_t c = model::ExecutionLimits::prefillTokenBudget;
  constexpr uint64_t pairs = (262144 - c) * c + c * (c + 1) / 2;
  Executor work;
  Scheduler scheduler({.limits = {.commandRows = 8192, .lanes = 2, .streamsWeights = true, .attentionPairs = pairs}},
                      work);
  require(scheduler.fitsColdGroups(17039) && !scheduler.fitsColdGroups(53 * c) &&
              !scheduler.fitsColdGroups(94 * c), "the cold simulation ignored the attention bound");
  scheduler.submit({.id = 1, .prefillTokens = 17039});
  scheduler.resourcesReady(1, 8192);
  scheduler.submit({.id = 2, .prefillTokens = 65});
  scheduler.resourcesReady(2, 0);
  const LaneShape shape{.requestId = 1, .alignColdGroup = true};
  const PlanInputs in{.shapes = {&shape, 1}};
  const auto other = scheduler.next(in);
  require(other && other->items.size() == 1 && other->items.front().requestId == 2,
          "a late short request took an unaligned part of the restored lane");
  scheduler.cancel(2);
  const auto own = scheduler.next(in);
  require(own && own->items.size() == 1 && own->items.front().promptOffset == 8192 &&
              own->items.front().tokenCount == 4096, "the first group shifted after a peer left");
}

// An exact junction merits promotion only after the first command.
void testMidpointReaderLifetime() {
  for (const bool cancelled : {false, true}) {
    GovernedHost host;
    host.setPressure(MemoryPressure::Normal);
    const auto config = host.connect({.midpointPairBytes = 2 * State().bytes()});
    test::EngineHarness h({.pages = 2048, .engine = config, .shape = test::commandShape(8192, 3, true)});
    std::vector<uint32_t> edit(16289, 17);
    h.engine.submit(h.request(1, edit));
    h.runUntilIdle();
    edit[8192] = 18;
    auto pin = h.cache.lookup(edit, {}, nullptr, 8192u);
    require(pin.resumeBoundary() == 8192 && pin.midpointPublication, "missing isolated midpoint");
    const auto point = h.cache.checkpointState(pin.state->kvBlock());
    pin = {};
    h.engine.submit(h.request(2, edit));
    require(h.tick() && h.engine.commandInFlight() && h.events.starts.back() == 8192 &&
                h.cache.isMidpoint(point) && !h.cache.yieldIdleMidpoint(),
            "the unproven reader promoted its source or lost it to replay");
    if (cancelled)
      h.engine.cancel(2, h.now());
    h.runUntilIdle();
    edit[8192] = 19;
    const auto stats = h.cache.snapshot().stateCache;
    require(!stats.pinned && !stats.inUse && !h.events.failedCount &&
                (h.events.reasons.at(2) == EngineFinishReason::Cancelled) == cancelled &&
                h.cache.isMidpoint(point) == cancelled && h.cache.probe(edit, {}, 8192u).cachedTokens() == 8192 &&
                h.cache.probe(edit, {}).cachedTokens() == (cancelled ? 0u : 8192u),
            "cancellation changed the spare or success failed to promote the junction");
  }
}

void testMidpointReplacedUnderReader() {
  for (const bool invalid : {false, true}) {
    GovernedHost host;
    host.setPressure(MemoryPressure::Normal);
    const auto config = host.connect({.prefillCheckpointTokens = 4096, .midpointPairBytes = 2 * State().bytes()});
    test::EngineHarness h({.pages = 2048, .engine = config, .shape = test::commandShape(8192, 1, true)});
    const std::vector<uint32_t> donor(16289, 17);
    h.engine.submit(h.request(1, donor));
    h.runUntilIdle();
    std::vector<uint32_t> edit(8192, 17);
    edit.resize(10241, 19);
    auto pin = h.cache.lookup(edit, {}, nullptr, 8192u);
    require(pin.resumeBoundary() == 8192, "replacement fixture missed its midpoint");
    const auto block = pin.state->kvBlock();
    const auto original = h.cache.checkpointState(block);
    if (invalid)
      h.model.nonFinitePrefills.insert(2);
    h.engine.submit(h.request(2, edit));
    require(h.tick() && h.engine.commandInFlight() && h.events.starts.back() == 8192,
            "the reader did not start from the old publication");
    // Replace the invalidated copy while the old lease still holds its entry.
    h.cache.invalidateState(block);
    h.cache.publishCompositeState(block, std::make_shared<State>(), true);
    pin = {};
    const auto fresh = h.cache.checkpointState(block);
    require(fresh && fresh.publication != original.publication && !h.cache.isMidpoint(fresh),
            "the replacement inherited the old midpoint identity");
    h.runUntilIdle();
    require(h.events.failedCount == static_cast<uint32_t>(invalid) && h.cache.retireCheckpointState(original) &&
                h.cache.checkpointState(block).publication == fresh.publication &&
                h.cache.snapshot().stateCache.invalidations == 1 && !h.cache.snapshot().stateCache.pinned,
            "a late reader result or stale retirement altered the new publication");
  }
}

void testMidpointHostChange() {
  GovernedHost host;
  host.setPressure(MemoryPressure::Normal);
  require(host.governor.admitsPromptMidpoint(State().bytes()), "the ample host refused the spare");
  // Simulate another process consuming headroom after reservation. Keep
  // system pressure normal and leave the governor's last sample untouched.
  host.memory.setHost(host.memory.hostBytes(), MemoryPressure::Normal);
  require(!host.governor.admitsPromptMidpoint(State().bytes()), "a stale sample admitted a spare");
}

void testRetainedPromptMidpoint() {
  enum class Case { Ample, Small, Tier, Paused, Disabled };
  for (const auto mode : {Case::Ample, Case::Small, Case::Tier, Case::Paused, Case::Disabled}) {
    GovernedHost host;
    host.setPressure(MemoryPressure::Normal);
    const uint64_t cap = mode == Case::Disabled ? 0 : (mode == Case::Small ? 1 : 2) * State().bytes();
    const auto config = host.connect({.prefillCheckpointTokens = 4096, .midpointPairBytes = cap});
    test::HarnessOptions options{.pages = 3072, .engine = config, .shape = test::commandShape(8192, 1, true)};
    if (mode == Case::Tier)
      options.tier = test::TierOptions{};
    test::EngineHarness h(std::move(options));
    std::vector<uint32_t> prompt(32769, 17);
    h.engine.submit(h.request(1, prompt));
    runUntilCheckpoint(h, 2);
    if (mode == Case::Paused)
      host.pause(true);
    runUntilCheckpoint(h, 3);
    if (mode == Case::Paused)
      host.pause(false);
    h.runUntilIdle();
    const bool kept = mode == Case::Ample;
    const auto cache = h.cache.snapshot().stateCache;
    require(cache.checkpointEntries == (kept ? 2u : 1u) && !cache.pinned &&
                h.engine.snapshot().checkpointPublications == 4 &&
                h.cache.lookup(prompt, {}).resumeBoundary() == 32768,
            "midpoint retention changed the plan or displaced the replay point");
    prompt[17011] = 18;
    const auto rows = h.model.prefillRows;
    h.engine.submit(h.request(2, prompt));
    h.runUntilIdle();
    const uint32_t hit = kept ? 16384 : 0;
    require(h.events.starts.back() == hit && h.model.prefillRows - rows == prompt.size() - hit &&
                h.events.completedCount == 2 && !h.events.failedCount,
            "an edit inside the document resumed at the wrong checkpoint");
  }
}

void testMidpointWithQueuedPeer() {
  test::EngineHarness h({.pages = 3072, .engine = {.prefillCheckpointTokens = 4096,
                                                  .midpointPairBytes = 2 * State().bytes()},
                         .shape = test::commandShape(8192, 1, true)});
  const std::vector<uint32_t> prompt(32769, 17);
  h.engine.submit(h.request(1, prompt));
  runUntilCheckpoint(h, 2);
  auto peer = h.request(2, std::vector<uint32_t>(65, 18));
  peer.priority = RequestPriority::Background;
  h.engine.submit(std::move(peer));
  runUntilCheckpoint(h, 3);
  require(h.events.starts.size() == 1 && h.cache.snapshot().stateCache.checkpointEntries == 1 &&
              h.cache.probe(prompt, {}).cachedTokens() == 20480,
          "a queued request did not suppress midpoint retention");
  h.runUntilIdle();
  require(h.events.completedCount == 2 && !h.events.failedCount, "a queued peer failed");
}

void testMidpointReclaimWithPeer() {
  GovernedHost host;
  host.setPressure(MemoryPressure::Normal);
  const auto config = host.connect({.prefillCheckpointTokens = 4096, .midpointPairBytes = 2 * State().bytes()});
  test::EngineHarness h({.pages = 3072, .engine = config, .shape = [](Executor &shape) {
                           test::commandShape(8192, 1, true)(shape);
                           shape.maximumLanes = 2;
                         }});
  const std::vector<uint32_t> prompt(32769, 17);
  std::vector<uint32_t> edit(16384, 17);
  edit.resize(19457, 19);
  auto donor = h.request(1, prompt);
  donor.priority = RequestPriority::Background;
  h.engine.submit(std::move(donor));
  runUntilCheckpoint(h, 3);
  // A probe observes both depths without refreshing either state's recency.
  const auto intact = [&] {
    return h.cache.probe(prompt, {}).cachedTokens() == 20480 && h.cache.probe(edit, {}, 16384u).cachedTokens() == 16384;
  };
  require(intact() && h.cache.snapshot().stateCache.checkpointEntries == 2, "missing midpoint fixture");

  // Refuse the arriving lane's replay state once. A reclaim must give up
  // the spare checkpoint while the donor is still in prefill.
  host.pause(true);
  h.model.deniedReservations = 1;
  const std::vector<uint32_t> shortPrompt(65, 20);
  auto peer = h.request(3, shortPrompt);
  peer.priority = RequestPriority::Foreground;
  h.engine.submit(std::move(peer));
  h.runUntil([&] { return h.events.usage.contains(3); }, "the foreground lane did not finish");
  const auto snapshot = h.engine.snapshot();
  require(!h.events.usage.contains(1) && !h.model.suspensions && snapshot.recycledStatePublications == 1 &&
              snapshot.resources.stateCache.checkpointEvictions == 1 && !snapshot.resources.stateCache.pinned &&
              h.cache.probe(shortPrompt, {}).cachedTokens() == 64 && !h.cache.probe(edit, {}, 16384u).cachedTokens() &&
              h.cache.probe(prompt, {}).cachedTokens() == 20480,
          "pressure took the donor's recovery point before its spare midpoint");
  host.pause(false);
  h.runUntilIdle();
  require(h.events.completedCount == 2 && !h.events.failedCount &&
              !h.cache.snapshot().stateCache.inUse && h.cache.probe(prompt, {}).cachedTokens() == 32768,
          "the donor did not finish cleanly after reclaim");
}

// Unrelated rolling states do not count against the new prompt's allowance.
void testMidpointOnWarmSequence() {
  for (const bool enabled : {false, true})
    for (const uint32_t cut : {8192u, 8448u}) {
      GovernedHost host;
      host.setPressure(MemoryPressure::Normal);
      const auto config = host.connect({.prefillCheckpointTokens = 4096,
                                        .midpointPairBytes = enabled ? 2 * State().bytes() : 0});
      test::EngineHarness h({.pages = 4096, .engine = config, .shape = test::commandShape(8192, 1, true)});
      const auto run = [&](uint64_t id, const std::vector<uint32_t> &tokens, uint32_t expected) {
        const auto rows = h.model.prefillRows;
        h.engine.submit(h.request(id, tokens));
        h.runUntilIdle();
        require(h.events.completedCount == id && !h.events.failedCount && h.events.starts.back() == expected &&
                    h.model.prefillRows - rows == tokens.size() - expected,
                "the edit replayed the wrong number of rows");
      };
      for (uint32_t i = 0; i < 4; ++i)
        run(i + 1, std::vector<uint32_t>(8193, 30 + i), 0);
      require(h.cache.snapshot().stateCache.checkpointEntries == 4, "the warm fixture lost a rolling state");
      const std::vector<uint32_t> prompt(16289, 17);
      run(5, prompt, 0);
      require(h.cache.snapshot().stateCache.checkpointEntries == (enabled ? 6u : 5u) &&
                  h.cache.probe(prompt, {}).cachedTokens() == 16288,
              "unrelated rolling points or the terminal replay state changed");
      for (uint32_t i = 0; i < 4; ++i) {
        std::vector<uint32_t> unrelated(8193, 30 + i);
        unrelated[4352] = 51;
        require(h.cache.probe(unrelated, {}).cachedTokens() == 4096, "an unrelated rolling point was displaced");
      }
      auto edit = prompt;
      edit[cut] = 18;
      require(!h.cache.probe(edit, {.images = {}, .salt = {.lo = 7}}, 8192u).cachedTokens(),
              "a midpoint crossed the request's cache salt");
      run(6, edit, enabled ? 8192 : 0);
      // At 8448, a midpoint hit leaves only 256 rows to the edit. The
      // junction the cold control would create must still be retained.
      // A different 16K donor takes the spare slot. A proven junction
      // keeps ordinary priority even when the first cut was page-exact.
      run(7, std::vector<uint32_t>(16289, 55), 0);
      edit[cut] = 19;
      run(8, edit, cut);
      require(h.cache.probe(prompt, {}).cachedTokens() == 16288 && !h.cache.snapshot().stateCache.pinned,
              "a branch displaced the donor's terminal state or leaked a lease");
    }
}

void testMidpointRotation() {
  for (const bool promote : {false, true}) {
    GovernedHost host;
    host.setPressure(MemoryPressure::Normal);
    const auto config = host.connect({.prefillCheckpointTokens = 4096, .midpointPairBytes = 2 * State().bytes()});
    test::EngineHarness h({.pages = 3072, .engine = config, .shape = test::commandShape(8192, 1, true)});
    const auto donor = [&](uint64_t id, uint32_t token) {
      std::vector<uint32_t> prompt(16289, token);
      h.engine.submit(h.request(id, prompt));
      h.runUntilIdle();
      require(h.events.completedCount == id && !h.events.failedCount, "donor did not complete");
      prompt[8448] = 18;
      return prompt;
    };
    const auto first = donor(1, 17);
    auto pin = h.cache.lookup(first, {}, nullptr, 8192u);
    require(pin.resumeBoundary() == 8192 && pin.state, "fixture did not pin the midpoint");
    const auto second = donor(2, 21);
    require(h.cache.probe(first, {}, 8192u).cachedTokens() == 8192 && !h.cache.probe(second, {}, 8192u).cachedTokens(),
            "a pinned point was rotated out or a second spare survived");
    const auto block = pin.state->kvBlock();
    pin = {};
    if (promote)
      require(h.cache.reuseStoredState(block), "the old midpoint did not become ordinary");
    const auto third = donor(3, 22);
    require(h.cache.probe(third, {}, 8192u).cachedTokens() == 8192 &&
                h.cache.probe(first, {}, 8192u).cachedTokens() == (promote ? 8192u : 0u) &&
                h.cache.probe(std::vector<uint32_t>(16289, 17), {}).cachedTokens() == 16288 &&
                h.cache.snapshot().stateCache.checkpointEntries == 4 && !h.cache.snapshot().stateCache.pinned,
            "rotation retired the wrong publication or retained too many spares");
  }
}

void testIdleMidpointGoesBeforeAnOlderCheckpoint() {
  GovernedHost host;
  host.setPressure(MemoryPressure::Normal);
  const auto config = host.connect({.prefillCheckpointTokens = 4096, .midpointPairBytes = 2 * State().bytes()});
  test::EngineHarness h({.pages = 2048, .engine = config, .shape = test::commandShape(8192, 1, true)});
  h.model.decodeStateCaptures = false;
  h.engine.submit(h.request(1, std::vector<uint32_t>(8193, 11)));
  h.runUntilIdle();
  h.engine.submit(h.request(2, std::vector<uint32_t>(16289, 17)));
  h.runUntilIdle();
  const std::vector<uint32_t> spare(8193, 17);
  const auto need = test::query({.cls = ClaimClass::InService}, {.stateBuffers = 1});
  const auto first = h.cache.peek(need, nullptr);
  require(first && h.cache.snapshot().stateCache.checkpointEntries == 3, "expected three disposable points");
  const auto second = h.cache.peek(need, &*first);
  require(second && first->key != second->key, "the walk returned the spare twice");
  {
    auto pin = h.cache.lookup(spare, {}, nullptr, 8192u);
    const auto pinned = h.cache.peek(need, nullptr);
    require(pin.resumeBoundary() == 8192 && pinned && pinned->key == second->key && !h.cache.yieldIdleMidpoint(),
            "the walk skipped an older checkpoint after the spare or reclaimed a pin");
  }
  const auto probe = h.cache.probe(spare, {}, 8192u);
  h.cache.setWantedChains({probe.restoredChain()});
  require(!h.cache.yieldIdleMidpoint(), "direct reuse stole a queued reader's state");
  h.cache.setWantedChains({});
  require(test::stateStep(h.cache).gave() && !h.cache.probe(spare, {}, 8192u).cachedTokens() &&
              h.cache.probe(std::vector<uint32_t>(4097, 11), {}).cachedTokens() == 4096 &&
              h.cache.probe(std::vector<uint32_t>(12289, 17), {}).cachedTokens() == 12288,
          "a newer spare displaced a rolling checkpoint under pressure");
}

// With 32,769 rows replay runs in its own command. With 32,737 rows
// it shares the last command with the checkpoint at 28,672.
void testMidpointYieldsToReplayCapture() {
  for (const bool grouped : {false, true})
    for (const bool pinned : {false, true}) {
      GovernedHost host;
      host.setPressure(MemoryPressure::Normal);
      const auto config = host.connect({.prefillCheckpointTokens = 4096, .midpointPairBytes = 2 * State().bytes()});
      test::EngineHarness h({.pages = 2048, .engine = config,
                             .shape = test::commandShape(8192, 1, true)});
      h.model.decodeStateCaptures = false;
      const std::vector<uint32_t> prompt(grouped ? 32737 : 32769, 17);
      constexpr uint32_t spare = 16384;
      constexpr uint32_t latest = 28672;
      const auto cached = [&](uint32_t end) {
        return h.cache.probe(std::vector<uint32_t>(end + 1, 17), {}, end).cachedTokens();
      };
      h.engine.submit(h.request(1, prompt));
      runUntilCheckpoint(h, grouped ? 3 : 4);
      require(cached(spare) == spare && cached(latest) == (grouped ? 24576u : latest),
              "the donor did not reach the command before its last checkpoint or replay");
      CacheLookup pin;
      if (pinned)
        pin = h.cache.lookup(std::vector<uint32_t>(spare + 1, 17), {}, nullptr, spare);
      // The grouped command can reserve its 28672 capture. The replay
      // state in either case needs a state the cache lets go of.
      bool oneFree = grouped;
      *h.model.evictedStateBytes = 0;
      h.model.reservationRoom = [&] {
        if (std::exchange(oneFree, false))
          return true;
        if (*h.model.evictedStateBytes < State().bytes())
          return false;
        *h.model.evictedStateBytes -= State().bytes();
        return true;
      };
      h.runUntilIdle();
      require(h.events.completedCount == 1 && !h.events.failedCount && !h.engine.snapshot().replayStatePublicationFailures &&
                  h.cache.probe(prompt, {}).cachedTokens() == prompt.size() - 1 &&
                  cached(spare) == (pinned ? spare : 0u) &&
                  cached(latest) == (pinned ? (grouped ? 24576u : spare) : latest),
              "a refused replay capture spent a rolling state before an idle spare or took a pin");
      pin = {};
      require(!h.cache.snapshot().stateCache.pinned && !h.cache.snapshot().stateCache.inUse,
              "a replay fallback leaked its lease or use");
    }
}

void testDurableReplyCheckpoints() {
  test::EngineHarness h({.pages = 256});
  h.model.decodeFinishes = false;
  h.model.decodeTokens = 8;
  const std::vector<uint32_t> prompt(64, 17);
  auto donor = h.request(1, prompt);
  donor.maxNewTokens = 3200;
  h.engine.submit(std::move(donor));
  h.runUntilIdle();
  require(h.events.outputs.at(1) == std::vector<uint32_t>(3200, 42), "incomplete donor reply");
  for (uint32_t depth : {1024u, 2048u, 3072u}) {
    auto prefix = prompt;
    prefix.resize(prompt.size() + depth, 42);
    prefix.push_back(43);  // The anchor is evaluated again on restore.
    const CacheLookup hit = h.cache.lookup(prefix, {});
    require(hit.resumeBoundary() == prompt.size() + depth && !h.cache.checkpointState(hit.state->kvBlock()),
            "the durable reply state was retired or left disposable at " + std::to_string(depth));
  }

  auto branch = prompt;
  branch.resize(prompt.size() + 2300, 42);
  branch.push_back(43);
  h.model.decodeTokens = 1;
  const auto prefilled = h.model.prefillRows;
  h.engine.submit(h.request(2, branch));
  h.runUntilIdle();
  require(h.events.starts.back() == prompt.size() + 2048 && h.model.prefillRows - prefilled == 253 &&
              h.events.completedCount == 2 && !h.events.failedCount,
          "a diverged follow-up did not prefill just the suffix after its durable state");
}

void testThinkingCloseReplyCheckpoint() {
  // One close exactly ends a page, the other lies inside it. Both must
  // survive subsequent rolling captures. Zero disables both triggers.
  for (const bool budget : {false, true})
    for (const uint32_t interval : {0u, 1024u}) {
      test::EngineHarness h({.engine = {.replyCheckpointTokens = interval}});
      h.model.decodeFinishes = false;
      const std::vector<uint32_t> prompt(64, 17);
      auto donor = h.request(1, prompt);
      donor.maxNewTokens = 160;
      const uint32_t close = budget ? 91 : 248069;
      if (budget)
        donor.thinkingBudget = ThinkingBudget{.tokens = 100, .end = {37, close}, .alsoEnds = 99};
      h.engine.submit(std::move(donor));
      const uint32_t before = budget ? 41 : 63;
      h.runUntil([&] { return h.events.emitted == before; }, "reply did not reach thinking close");
      h.model.poisonRequest = 1;
      h.model.poisonToken = close;
      h.runUntil([&] { return h.events.emitted == before + 1; }, "thinking close did not arrive");
      h.model.poisonToken.reset();
      h.runUntilIdle();
      auto branch = prompt;
      const auto &output = h.events.outputs.at(1);
      require(output.at(before) == close, "fixture missed its close token");
      branch.insert(branch.end(), output.begin(), output.begin() + 64);
      branch.push_back(43);
      h.engine.submit(h.request(2, branch));
      h.runUntilIdle();
      require(h.events.starts.back() == (interval ? 128u : 32u) && h.events.completedCount == 2,
              "thinking close did not follow the configured policy at the next captured page");
    }
}

void testDurableReplyStatesUnderPressure() {
  GovernedHost host;
  static_cast<void>(host.governor.evaluate());
  test::EngineHarness h({.pages = 128, .engine = host.connect({.replyCheckpointTokens = 64})});
  h.model.decodeFinishes = false;
  h.model.decodeTokens = 8;
  auto donor = h.request(1, std::vector<uint32_t>(64, 17));
  donor.maxNewTokens = 256;
  // Decline one durable boundary. The next page may still capture.
  h.model.denyReservationAt = 128;
  h.engine.submit(std::move(donor));
  h.runUntilIdle();
  const auto before = h.cache.snapshot().stateCache;
  require(before.entries >= 3 && !before.pinned && h.events.completedCount == 1,
          "tight reply capture failed its request or pinned the reply states");
  host.pause(true);
  h.model.reservationRoom = [&] {
    if (*h.model.evictedStateBytes < 64)
      return false;
    *h.model.evictedStateBytes -= 64;
    return true;
  };
  *h.model.evictedStateBytes = 0;
  h.model.decodeTokens = 1;
  // Several new replay points must replace ordinary history in the same pool.
  for (uint32_t id = 2; id <= 8; ++id) {
    h.engine.submit(h.request(id, std::vector<uint32_t>(65, id)));
    h.runUntilIdle();
  }
  const auto after = h.cache.snapshot().stateCache;
  std::vector<uint32_t> old(64, 17);
  old.resize(320, 42);
  require(h.events.completedCount == 8 && !h.events.failedCount && after.evictions > before.evictions &&
              !after.pinned && !h.cache.lookup(old, {}).resumeBoundary(),
          "durable reply states starved new requests or survived ordinary eviction");
}

void testReplyCheckpointPromotionResumesAfterPressure() {
  GovernedHost host;
  host.setPressure(MemoryPressure::Normal);
  test::EngineHarness h({.engine = host.connect({.replyCheckpointTokens = 64})});
  h.model.decodeFinishes = false;
  h.model.decodeTokens = 8;
  const std::vector<uint32_t> prompt(64, 17);
  auto donor = h.request(1, prompt);
  donor.maxNewTokens = 384;
  h.engine.submit(std::move(donor));
  h.runUntil([&] { return h.events.emitted >= 80; }, "reply did not reach its first checkpoint");
  host.setPressure(MemoryPressure::Critical);
  h.runUntil([&] { return h.events.emitted >= 160; }, "reply stopped under critical pressure");
  host.setPressure(MemoryPressure::Normal);
  h.runUntil([&] { return h.events.emitted >= 208; }, "reply stopped after critical pressure");
  host.leaveRoom(0);
  h.runUntil([&] { return h.events.emitted >= 272; }, "reply stopped at the engine limit");
  host.leaveRoom(std::nullopt);
  h.runUntilIdle();

  const auto resume = [&](uint32_t replyTokens) {
    auto branch = prompt;
    branch.resize(prompt.size() + replyTokens, 42);
    branch.push_back(43);
    return h.cache.lookup(branch, {}).resumeBoundary();
  };
  require(resume(128) == prompt.size() + 64 && resume(256) == prompt.size() + 192 &&
              resume(352) > prompt.size() + 272 &&
              h.events.completedCount == 1 && !h.events.failedCount,
          "reply checkpoints did not follow host pressure and the engine budget");
}

} // namespace

std::span<const test::TestCase> checkpointsTests() {
  static constexpr test::TestCase kTests[] = {
      {"testMidpointStreamedGroups", testMidpointStreamedGroups},
      {"testIsolatedMidpointAdmission", testIsolatedMidpointAdmission},
      {"testIsolatedMidpointRecapture", testIsolatedMidpointRecapture},
      {"testIsolatedMidpointReclaimDuringAdmission", testIsolatedMidpointReclaimDuringAdmission},
      {"testColdMidpointScheduler", testColdMidpointScheduler},
      {"testMidpointReaderLifetime", testMidpointReaderLifetime},
      {"testMidpointReplacedUnderReader", testMidpointReplacedUnderReader},
      {"testMidpointHostChange", testMidpointHostChange},
      {"testRetainedPromptMidpoint", testRetainedPromptMidpoint},
      {"testMidpointWithQueuedPeer", testMidpointWithQueuedPeer},
      {"testMidpointReclaimWithPeer", testMidpointReclaimWithPeer},
      {"testMidpointOnWarmSequence", testMidpointOnWarmSequence},
      {"testMidpointRotation", testMidpointRotation},
      {"testIdleMidpointGoesBeforeAnOlderCheckpoint", testIdleMidpointGoesBeforeAnOlderCheckpoint},
      {"testMidpointYieldsToReplayCapture", testMidpointYieldsToReplayCapture},
      {"testDurableReplyCheckpoints", testDurableReplyCheckpoints},
      {"testThinkingCloseReplyCheckpoint", testThinkingCloseReplyCheckpoint},
      {"testDurableReplyStatesUnderPressure", testDurableReplyStatesUnderPressure},
      {"testReplyCheckpointPromotionResumesAfterPressure", testReplyCheckpointPromotionResumesAfterPressure},
      {"testConcurrentProgressRetainsAtMostOnePointPerLane", testConcurrentProgressRetainsAtMostOnePointPerLane},
      {"testSharedCheckpointSurvivesPeerRollingReplacement", testSharedCheckpointSurvivesPeerRollingReplacement},
      {"testRepeatedRetriesRollTheRestoredCheckpoint", testRepeatedRetriesRollTheRestoredCheckpoint},
      {"testRetryCancelledBeforeNextCheckpointKeepsItsSource", testRetryCancelledBeforeNextCheckpointKeepsItsSource},
      {"testRestoredCheckpointAtReplayEndBecomesOrdinary", testRestoredCheckpointAtReplayEndBecomesOrdinary},
      {"testRetryRetiresCheckpointAtDeeperJunction", testRetryRetiresCheckpointAtDeeperJunction},
      {"testPinnedCheckpointSkipsReplacementButNotOrdinaryState",
       testPinnedCheckpointSkipsReplacementButNotOrdinaryState},
      {"testPinnedPredecessorTakesNoRoomFromOtherStates", testPinnedPredecessorTakesNoRoomFromOtherStates},
      {"testPinnedPredecessorReleasedDuringTheCommand", testPinnedPredecessorReleasedDuringTheCommand},
      {"testFailedReplacementContinuesWithoutRecoveryPoint", testFailedReplacementContinuesWithoutRecoveryPoint},
      {"testRollingHandleCannotRetirePromotedState", testRollingHandleCannotRetirePromotedState},
      {"testCheckpointRetiresOnceItsSuccessorIsPublished", testCheckpointRetiresOnceItsSuccessorIsPublished},
      {"testInterruptedCommandKeepsTheLanesCheckpoint", testInterruptedCommandKeepsTheLanesCheckpoint},
      {"testRefusedStateTakesTheCheckpointAfterItsCommand", testRefusedStateTakesTheCheckpointAfterItsCommand},
      {"testJunctionRetiresEarlierProgressPoint", testJunctionRetiresEarlierProgressPoint},
      {"testSecondConversationResumesFromTheLastCheckpoint", testSecondConversationResumesFromTheLastCheckpoint},
      {"testShortSharedPrefixFindsAndKeepsNoCheckpoint", testShortSharedPrefixFindsAndKeepsNoCheckpoint},
      {"testKeptCheckpointGoesFirstUnderPressure", testKeptCheckpointGoesFirstUnderPressure},
      {"testSharedCheckpointSurvivesPeerReplayPoint", testSharedCheckpointSurvivesPeerReplayPoint},
      {"testReplayPointWithoutRoomTakesItsOwnCheckpoint", testReplayPointWithoutRoomTakesItsOwnCheckpoint},
      {"testStatePastTheReplayPointKeepsTheCheckpoint", testStatePastTheReplayPointKeepsTheCheckpoint},
      {"testReplayPointWithoutRoomTakesTheCheckpointItsCommandCaptures",
       testReplayPointWithoutRoomTakesTheCheckpointItsCommandCaptures},
      {"testShortSuffixContinuesCheckpointDraftState", testShortSuffixContinuesCheckpointDraftState},
      {"testDefaultCheckpointRestoresLatestCommittedPrefix", testDefaultCheckpointRestoresLatestCommittedPrefix},
      {"testCheckpointsSkipNearResumeAndReplayBoundaries", testCheckpointsSkipNearResumeAndReplayBoundaries},
  };
  return kTests;
}
