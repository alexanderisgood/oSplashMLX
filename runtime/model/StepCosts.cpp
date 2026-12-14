#include "model/StepCosts.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace splash::model {
namespace {

// A step of each rows T over `chances.size()` lanes of up to `cap` rows a
// lane, each lane's chances its first cap - 1 (which its tree took in
// order): T's expected accepted tokens, its anchors and its T - lanes
// largest chances, expected[T - lanes]. The same merge also gives the
// narrow cap's prefixes by skipping each lane's rows past its first block.
struct Pool final {
  // One prefix per proposal, plus the anchors. The verify ABI bounds a
  // step to 8 lanes, so the merge needs no allocation per decode cycle.
  static constexpr size_t kWide = StepCosts::kLanes * (StepCosts::kWideCap - 1) + 1;
  static constexpr size_t kNarrow = StepCosts::kLanes * (StepCosts::kNarrowCap - 1) + 1;
  uint32_t extra = 0, narrowExtra = 0;
  std::array<double, kWide> expected{};
  std::array<double, kNarrow> narrow{};
  // Its passes over history, the sum over lanes of a lane's history in
  // thousands of tokens times the passes its rows take (`contexts` given).
  std::array<double, kWide> passes{};
};

// The passes a lane of `rows` rows takes, a pass a draft's block of rows.
uint32_t passesOf(uint32_t rows) { return (rows + StepCosts::kNarrowCap - 1) / StepCosts::kNarrowCap; }

Pool poolOf(std::span<const std::span<const float>> chances, uint32_t cap, std::span<const uint64_t> contexts = {}) {
  const auto history = [&](size_t lane) { return lane < contexts.size() ? double(contexts[lane]) / 1000.0 : 0.0; };
  double anchors = 0.0;
  for (size_t lane = 0; lane < chances.size(); ++lane)
    anchors += history(lane);
  Pool pool;
  pool.expected[0] = pool.narrow[0] = double(chances.size());
  pool.passes[0] = anchors;
  std::array<uint32_t, StepCosts::kLanes> held;
  held.fill(1);
  const auto next = [&](size_t lane) { return chances[lane][held[lane] - 1]; };
  for (;;) {
    // Keep the earlier lane on ties, as the GPU selector does when ranking
    // candidates in lane order. This determines which history gets a second pass.
    std::optional<size_t> taker;
    for (size_t lane = 0; lane < chances.size(); ++lane)
      if (held[lane] < std::min<size_t>(chances[lane].size() + 1, cap) &&
          (!taker || next(lane) > next(*taker)))
        taker = lane;
    if (!taker)
      return pool;
    const double chance = std::clamp(double(next(*taker)), 0.0, 1.0);
    const uint32_t row = ++held[*taker], i = ++pool.extra;
    pool.expected[i] = pool.expected[i - 1] + chance;
    if (row <= StepCosts::kNarrowCap) {
      const uint32_t n = ++pool.narrowExtra;
      pool.narrow[n] = pool.narrow[n - 1] + chance;
    }
    pool.passes[i] = pool.passes[i - 1] + (passesOf(row) - passesOf(row - 1)) * history(*taker);
  }
}

} // namespace

namespace {

// The same classes for every lane count.
std::array<std::vector<uint32_t>, SPLASH_MAXIMUM_BATCH_WIDTH> everyLane(std::span<const uint32_t> classes) {
  std::array<std::vector<uint32_t>, SPLASH_MAXIMUM_BATCH_WIDTH> each;
  each.fill({classes.begin(), classes.end()});
  return each;
}

// Throws unless each lane count's classes start a step of one row and rise.
void requireClasses(std::span<const std::vector<uint32_t>, SPLASH_MAXIMUM_BATCH_WIDTH> classes) {
  for (const std::vector<uint32_t> &each : classes)
    if (each.empty() || each.front() != 1 || !std::ranges::is_sorted(each))
      throw std::invalid_argument("invalid step classes");
}

} // namespace

StepCosts::StepCosts(std::span<const uint32_t> classes, uint32_t mostRows, bool rising)
    : StepCosts(everyLane(classes), mostRows, rising) {}

StepCosts::StepCosts(std::span<const std::vector<uint32_t>, kLanes> classesOf, uint32_t mostRows, bool rising) {
  requireClasses(classesOf);
  if (!mostRows)
    throw std::invalid_argument("invalid step classes");
  for (uint32_t lanes = 1; lanes <= kLanes; ++lanes) {
    const std::vector<uint32_t> &classes = classesOf[lanes - 1];
    std::vector<Point> &points = tables_[lanes - 1];
    // The narrow cap's last step: a draft's block a lane, or the most rows
    // where they hold less (the tables of more lanes than a runtime of few
    // runs, whose steps hold its most rows), where the wide cap's point is
    // measured too.
    const uint32_t most = std::min(lanes * kWideCap, mostRows), narrow = std::min(lanes * kNarrowCap, most);
    if (most <= lanes)
      throw std::invalid_argument("a step's most rows hold nothing past its lanes' anchors");
    // A class starts where the kernels change and where the cap does.
    std::vector<uint32_t> starts(classes.begin(), classes.end());
    starts.push_back(narrow + 1);
    std::ranges::sort(starts);
    const auto [end, last] = std::ranges::unique(starts);
    starts.erase(end, last);
    for (size_t i = 0; i < starts.size(); ++i) {
      const uint32_t first = std::max(starts[i], lanes);
      const uint32_t lastRow = std::min(i + 1 < starts.size() ? starts[i + 1] - 1 : most, most);
      // A class of the anchors alone yields a token a lane: the next class
      // beats it wherever a lane's best row has a chance of a few percent.
      if (first > lastRow || lastRow == lanes)
        continue;
      const uint32_t cap = lastRow <= narrow ? kNarrowCap : kWideCap;
      if (rising && first < lastRow) {
        points.push_back({.first = first, .last = first, .cap = cap});
        points.push_back({.first = first + 1, .last = lastRow, .cap = cap, .rises = true});
      } else {
        points.push_back({.first = first, .last = lastRow, .cap = cap});
      }
    }
    // What the wide cap adds to a step of a draft's block a lane, where a
    // lane takes more than a draft's block: from two lanes, after the narrow
    // cap's point there.
    const auto atNarrow = std::ranges::find(points, narrow, &Point::last);
    if (lanes > 1 && atNarrow != points.end())
      points.insert(atNarrow + 1, {.first = narrow, .last = narrow, .cap = kWideCap});
  }
}

std::vector<StepCosts::Point> &StepCosts::table(uint32_t lanes) {
  if (!lanes || lanes > kLanes)
    throw std::invalid_argument("invalid step lane count");
  return tables_[lanes - 1];
}

const std::vector<StepCosts::Point> &StepCosts::table(uint32_t lanes) const {
  if (!lanes || lanes > kLanes)
    throw std::invalid_argument("invalid step lane count");
  return tables_[lanes - 1];
}

std::span<const StepCosts::Point> StepCosts::points(uint32_t lanes) const { return table(lanes); }

std::vector<ops::StepRows> StepCosts::steps(uint32_t lanes) const {
  std::vector<ops::StepRows> steps;
  for (const Point &point : table(lanes))
    steps.push_back({lanes, point.last, point.cap});
  return steps;
}

uint32_t StepCosts::lanePages(size_t points) {
  return static_cast<uint32_t>((1 + (points + 1) * kWideCap + SPLASH_TARGET_KV_BLOCK_TOKENS - 1) /
                               SPLASH_TARGET_KV_BLOCK_TOKENS);
}

void StepCosts::requireRunway(uint32_t first, uint32_t runway, uint32_t lanes) const {
  for (uint32_t count = 1; count <= lanes; ++count)
    if (first + count * lanePages(table(count).size()) > runway)
      throw std::logic_error("a lane count's step costs take more pages than the startup runway");
}

namespace {

double median(std::vector<double> times) {
  std::ranges::sort(times);
  const size_t half = times.size() / 2;
  return times.size() % 2 ? times[half] : 0.5 * (times[half - 1] + times[half]);
}

bool timed(double ms) { return std::isfinite(ms) && ms > 0.0; }

} // namespace

void StepCosts::measure(uint32_t lanes, std::span<const std::vector<double>> replays) {
  std::vector<Point> &points = table(lanes);
  if (replays.empty() || std::ranges::any_of(replays, [&](const std::vector<double> &replay) {
        return replay.size() != points.size() ||
               !std::ranges::all_of(replay, timed);
      }))
    throw std::invalid_argument("invalid step replays");
  for (size_t point = 0; point < points.size(); ++point) {
    std::vector<double> times;
    for (const std::vector<double> &replay : replays)
      times.push_back(replay[point]);
    points[point].milliseconds = median(std::move(times));
  }
}

double StepCosts::level(uint32_t lanes, std::span<const double> replays) const {
  if (!measured(lanes) || replays.empty() || !std::ranges::all_of(replays, timed))
    throw std::invalid_argument("invalid level check");
  return table(lanes).back().milliseconds / median({replays.begin(), replays.end()});
}

void StepCosts::forget() {
  perPass_ = passesTimesExcess_ = passesSquared_ = 0.0;
  for (std::vector<Point> &points : tables_)
    for (Point &point : points) point.milliseconds = 0.0;
}

std::string StepCosts::text(uint32_t lanes) const {
  if (!measured(lanes))
    throw std::logic_error("an unmeasured lane count has no costs to keep");
  std::ostringstream line;
  line << std::setprecision(9);
  const char *separator = "";
  for (const Point &point : table(lanes)) {
    line << separator << point.last << ':' << point.cap << ':' << point.milliseconds;
    separator = " ";
  }
  return line.str();
}

void StepCosts::recall(uint32_t lanes, std::string_view line) {
  std::vector<Point> &points = table(lanes);
  std::istringstream text{std::string(line)};
  std::vector<double> costs;
  for (const Point &point : points) {
    uint32_t last = 0, cap = 0;
    double milliseconds = 0.0;
    char colon = 0, second = 0;
    if (!(text >> last >> colon >> cap >> second >> milliseconds) || colon != ':' || second != ':' ||
        last != point.last || cap != point.cap || !std::isfinite(milliseconds) || milliseconds <= 0.0)
      return;
    costs.push_back(milliseconds);
  }
  if (!(text >> std::ws).eof())
    return;
  for (size_t point = 0; point < points.size(); ++point)
    points[point].milliseconds = costs[point];
}

ops::StepRows StepCosts::block(std::span<const uint32_t> holds) {
  ops::StepRows step{.lanes = uint32_t(holds.size()), .rows = 0, .laneCap = kNarrowCap};
  for (const uint32_t held : holds)
    step.rows += std::min(held, kNarrowCap);
  ops::requireStepRows(step);
  return step;
}

ops::StepRows StepCosts::forced(uint32_t lanes, uint32_t rows, std::optional<uint32_t> laneCap) {
  const uint32_t clamped = std::clamp(rows, lanes, lanes * laneCap.value_or(kWideCap));
  return {lanes, clamped, laneCap.value_or(ops::verifyLaneCap(clamped, lanes))};
}

bool StepCosts::measured(uint32_t lanes) const {
  const std::vector<Point> &points = table(lanes);
  return !points.empty() && std::ranges::all_of(points, [](const Point &point) { return point.milliseconds > 0.0; });
}

double StepCosts::price(uint32_t lanes, uint32_t rows, uint32_t cap) const {
  const std::vector<Point> &points = table(lanes);
  // The anchors alone, a class no table measures, cost at most the lowest
  // point.
  if (rows <= lanes)
    return points.front().milliseconds;
  auto point = points.begin();
  while (point != points.end() && point->last < rows)
    ++point;
  if (point == points.end())
    throw std::invalid_argument("a step of more rows than its lane count's table");
  // A rising class's step costs the line from its first rows' point.
  const double atRows = point->rises && point != points.begin()
                            ? std::prev(point)->milliseconds +
                                  (point->milliseconds - std::prev(point)->milliseconds) *
                                      (double(rows) - std::prev(point)->last) / (point->last - std::prev(point)->last)
                            : point->milliseconds;
  if (cap <= point->cap) return atRows;
  const uint32_t narrow = std::min(lanes * kNarrowCap, points.back().last);
  // What the wide cap adds at a draft's block a lane (or the most rows), which a narrow class's
  // step at the wide cap adds to its point (none at one lane, whose narrow
  // steps hold no lane past the narrow cap). The wide cap runs the narrow
  // cap's kernels over more rows a lane, so it adds no less than none: a
  // measurement below that is noise (Qwen3.6-35B-A3B's three lanes, -0.4%).
  const auto atNarrow = [&](uint32_t c) {
    return std::ranges::find_if(points, [&](const Point &p) { return p.last == narrow && p.cap == c; });
  };
  const auto wide = atNarrow(kWideCap);
  if (wide == points.end()) return atRows;
  return atRows + std::max(wide->milliseconds - atNarrow(kNarrowCap)->milliseconds, 0.0);
}

namespace {
double samplePasses(const ops::StepRows &step, std::span<const uint32_t> laneRows,
                    std::span<const uint64_t> contexts, double milliseconds) {
  if (!timed(milliseconds) || laneRows.size() != step.lanes || contexts.size() != step.lanes)
    throw std::invalid_argument("invalid step sample");
  double passes = 0.0;
  for (size_t lane = 0; lane < step.lanes; ++lane)
    passes += passesOf(std::max(laneRows[lane], 1U)) * double(contexts[lane]) / 1000.0;
  return passes;
}
} // namespace

void StepCosts::observeContext(const ops::StepRows &step, std::span<const uint32_t> laneRows,
                               std::span<const uint64_t> contexts, double milliseconds) {
  const double passes = samplePasses(step, laneRows, contexts, milliseconds);
  if (!measured(step.lanes)) return;
  // A stall counts at twice the cycle's predicted cost, as 1.6.2's line
  // counted one: dropped, every cycle at a history whose passes the table
  // lacks would read as a stall from a k of none, which would never learn.
  const double table = price(step.lanes, step.rows, step.laneCap);
  const double wall = std::min(milliseconds, 2.0 * (table + perPass_ * passes));
  passesTimesExcess_ = kContextDecay * passesTimesExcess_ + passes * (wall - table);
  passesSquared_ = kContextDecay * passesSquared_ + passes * passes;
  perPass_ = passesSquared_ > 0.0 ? std::max(passesTimesExcess_ / passesSquared_, 0.0) : 0.0;
}

void StepCosts::observeStep(const ops::StepRows &step, std::span<const uint32_t> laneRows,
                            std::span<const uint64_t> contexts, double milliseconds) {
  const double passes = samplePasses(step, laneRows, contexts, milliseconds);
  if (!measured(step.lanes)) return;
  const double base = price(step.lanes, step.rows, step.laneCap);
  const double observed = milliseconds - perPass_ * passes;
  const double prediction = base + perPass_ * passes;
  if (milliseconds > 2.5 * prediction) return;
  // A history estimate learned at a short prompt can exceed the whole
  // next cycle. Correct only the slope and only with a positive excess.
  // A sample at or below the base can otherwise erase the fit at a long
  // prompt, leaving ordinary cycles above the stall cutoff indefinitely.
  if (observed <= 0.0 || milliseconds < 0.4 * prediction) {
    if (passes >= 1.0 && milliseconds > base)
      observeContext(step, laneRows, contexts, milliseconds);
    return;
  }
  // Give a first long history to the context fit before using it to move the intercept.
  if (passesSquared_ == 0.0 && passes >= 1.0) {
    observeContext(step, laneRows, contexts, milliseconds);
    return;
  }
  auto &points = table(step.lanes);
  auto last = std::ranges::lower_bound(points, step.rows, {}, &Point::last);
  if (last == points.end()) return;
  // A rising class interpolates its two end points. Shift both by the same residual.
  auto first = last;
  if (last->rises && step.rows < last->last) --first;
  if (last + 1 != points.end() && last[1].last == last->last && last[1].cap == step.laneCap) {
    // At the shared endpoint price() charges at least the narrow price.
    // Inside this class, moving the narrow endpoint alone would cancel
    // the update in the wide surcharge. Move the paired point with it.
    last[1].milliseconds = std::max(last[1].milliseconds, last->milliseconds);
    ++last;
    if (step.rows == last->last) first = last;
  }
  const double delta = 0.05 * (observed - base);
  for (auto point = first; point <= last; ++point)
    point->milliseconds = std::max(point->milliseconds + delta, point->milliseconds * 0.4);
  // Pool adjacent points only as far as this adjustment crossed their prices.
  for (auto point = first; point != points.begin() && point[-1].milliseconds > point->milliseconds; --point)
    point[-1].milliseconds = point->milliseconds;
  for (auto point = last; point + 1 != points.end() && point[1].milliseconds < point->milliseconds; ++point)
    point[1].milliseconds = point->milliseconds;
  // At short histories the slope is poorly identified. Let the base follow clock drift
  // without teaching a large per-pass cost from a tiny regressor.
  if (passes >= 1.0) observeContext(step, laneRows, contexts, milliseconds);
}

StepCosts::Choice StepCosts::choose(std::span<const std::span<const float>> chances,
                                    std::span<const uint64_t> contexts) const {
  const auto lanes = static_cast<uint32_t>(chances.size());
  const std::vector<Point> &points = table(lanes);
  if (!measured(lanes)) {
    // A draft's block a lane at the narrow cap, --verify-rows all's step, as
    // far as the lanes' chances fill it.
    const Pool block = poolOf(chances, kNarrowCap);
    const uint32_t rows = std::min(lanes + block.extra, points.back().last);
    return {.step = {lanes, rows, kNarrowCap}, .expected = block.expected[rows - lanes]};
  }
  const Pool pool = poolOf(chances, kWideCap, contexts);
  // The most rows the lanes' chances fill.
  const uint32_t bound = lanes + pool.extra;
  // Compare the two caps at the same row count. A lane's ninth row can
  // outrank another lane's eighth but cost an extra pass over its history.
  // The narrow cap lets the selector spend that row on the other lane.
  Choice best{.step = {lanes, lanes, kNarrowCap},
              .expected = double(lanes),
              .milliseconds = price(lanes, lanes, kNarrowCap) + perPass_ * pool.passes[0]};
  for (uint32_t rows = lanes + 1; rows <= std::min(bound, points.back().last); ++rows) {
    const auto consider = [&](uint32_t cap, double expected, double passes) {
      const double milliseconds = price(lanes, rows, cap) + perPass_ * passes;
      if (expected / milliseconds > best.expected / best.milliseconds)
        best = {.step = {lanes, rows, cap}, .expected = expected, .milliseconds = milliseconds};
    };
    const uint32_t extra = rows - lanes;
    if (extra <= pool.narrowExtra) {
      consider(kNarrowCap, pool.narrow[extra], pool.passes[0]);
      // The wide cap cannot be cheaper or take fewer passes.
      if (pool.expected[extra] <= pool.narrow[extra])
        continue;
    }
    consider(kWideCap, pool.expected[extra], pool.passes[extra]);
  }
  return best;
}

namespace {

// A cycle's cost at 1, 2, 4 and 8 rows a lane, for one to eight lanes
// (every row costs 1): the mean shape of Qwen3.8-Flash-Next's cycles
// (resident and with 12 GB of experts) and Qwen3.6-35B-A3B's (resident and
// with 4 GB), 1.6.2's seed, which measured one to four lanes; five to eight
// take four lanes' shape until their own cycles move the line.
constexpr std::array<std::array<double, 4>, CostLine::kLanes> kSeed{{
    {0.60, 0.69, 0.85, 1.0},
    {0.50, 0.58, 0.74, 1.0},
    {0.45, 0.52, 0.70, 1.0},
    {0.40, 0.47, 0.67, 1.0},
    {0.40, 0.47, 0.67, 1.0},
    {0.40, 0.47, 0.67, 1.0},
    {0.40, 0.47, 0.67, 1.0},
    {0.40, 0.47, 0.67, 1.0},
}};

} // namespace

CostLine::CostLine(std::span<const uint32_t> classes) : CostLine(everyLane(classes)) {}

CostLine::CostLine(std::span<const std::vector<uint32_t>, kLanes> classes) {
  requireClasses(classes);
  std::ranges::copy(classes, classes_.begin());
}

double CostLine::seed(uint32_t lanes, uint32_t rows) {
  if (!lanes || lanes > kLanes || rows < lanes || rows > lanes * kBlockRows)
    throw std::invalid_argument("invalid cost line rows");
  const double perLane = double(rows) / lanes;
  const std::array<double, 4> knots{1.0, 2.0, 4.0, 8.0};
  const std::array<double, 4> &shape = kSeed[lanes - 1];
  uint32_t upper = 1;
  while (upper < 3 && perLane > knots[upper])
    ++upper;
  const double t = (perLane - knots[upper - 1]) / (knots[upper] - knots[upper - 1]);
  return shape[upper - 1] + t * (shape[upper] - shape[upper - 1]);
}

double CostLine::seedSlope(uint32_t lanes) {
  const uint32_t first = lanes, last = lanes * kBlockRows;
  return (seed(lanes, last) - seed(lanes, first)) / double(last - first);
}

const CostLine::Cost &CostLine::table(uint32_t lanes, bool constrained) const {
  if (!lanes || lanes > kLanes)
    throw std::invalid_argument("invalid cost line lane count");
  return tables_[constrained ? 1 : 0][lanes - 1];
}

std::optional<std::pair<double, double>> CostLine::line(uint32_t lanes, bool constrained) const {
  const Cost &cost = table(lanes, constrained);
  if (cost.weight <= 0.0)
    return std::nullopt;
  const double meanRows = cost.rows / cost.weight, meanTime = cost.time / cost.weight;
  const double spread = std::max(cost.rowsSquared / cost.weight - meanRows * meanRows, 0.0);
  const double covariance = cost.rowsTime / cost.weight - meanRows * meanTime;
  // The seed's slope at the cycles' level, worth kPriorCycles cycles whose
  // rows spread by a row a lane.
  const double priorSlope =
      seedSlope(lanes) * meanTime / seed(lanes, static_cast<uint32_t>(std::lround(meanRows)));
  const double priorSpread = double(lanes) * lanes;
  const double slope = std::max(
      (cost.weight * covariance + kPriorCycles * priorSpread * priorSlope) /
          (cost.weight * spread + kPriorCycles * priorSpread),
      0.0);
  return std::pair{meanTime - slope * meanRows, slope};
}

double CostLine::floor(uint32_t lanes, bool constrained) const {
  const Cost &cost = table(lanes, constrained);
  if (cycles_[constrained ? 1 : 0][lanes - 1] % kExploreCycles == kExploreCycles - 1)
    return 0.0;
  // Before a sample, the seed's slope at the rate of the one cycle whose
  // tokens need none: the anchors alone, a token a lane at the seed's cost of
  // a row a lane.
  const auto fit = line(lanes, constrained);
  if (!fit)
    return seedSlope(lanes) * lanes / seed(lanes, lanes);
  // A cycle of no rows costs no less than nothing, so a row costs at most the
  // cycles' time a row. A slope past that (after a stall, or a cold start at
  // many rows) would put the floor over the cycles' tokens a row, and over 1
  // where they retained every row, which leaves out a forced chain's rows,
  // estimated 1, that the target is certain to accept.
  return std::min(fit->second, cost.time / cost.rows) * cost.tokens / cost.time;
}

StepCosts::Choice CostLine::choose(std::span<const std::span<const float>> chances, std::span<const uint32_t> holds,
                                   bool constrained) const {
  const auto lanes = static_cast<uint32_t>(chances.size());
  const auto floor = static_cast<float>(this->floor(lanes, constrained));
  if (holds.size() != chances.size())
    throw std::invalid_argument("a step's lanes hold no rows of their own");
  // Without a floor, a draft's block a lane.
  StepCosts::Choice choice{.step = StepCosts::block(holds), .floor = floor};
  if (!(floor > 0.0F))
    return choice;
  // The lanes' anchors and their chances the floor passes, no more of a lane
  // than the block gives it, or a draft's block of rows in all where they
  // are fewer, and the last rows of the class that holds them.
  uint32_t passed = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const auto above = std::ranges::count_if(chances[lane], [&](float chance) { return chance >= floor; });
    passed += std::min({1 + static_cast<uint32_t>(above), holds[lane], kBlockRows});
  }
  passed = std::max(passed, kBlockRows);
  if (const auto next = std::ranges::upper_bound(classes_[lanes - 1], passed); next != classes_[lanes - 1].end())
    choice.step.rows = std::min(choice.step.rows, *next - 1);
  return choice;
}

void CostLine::observe(uint32_t lanes, bool constrained, uint32_t rows, uint32_t tokens, double milliseconds) {
  static_cast<void>(table(lanes, constrained));
  if (rows < lanes || rows > lanes * kBlockRows || tokens < lanes || tokens > rows || !std::isfinite(milliseconds) ||
      milliseconds <= 0.0)
    throw std::invalid_argument("invalid cost line cycle");
  const size_t policy = constrained ? 1 : 0;
  ++cycles_[policy][lanes - 1];
  Cost &cost = tables_[policy][lanes - 1];
  // A cycle counts at most twice the larger of its line's price and the
  // mean: the mean keeps the bound up where a stall tilted the line to next
  // to nothing, since a bound at the line alone would hold it there, and a
  // cycle the bound cuts still counts, so that costs that step up and stay
  // up move the line.
  double counted = milliseconds;
  if (const auto fit = line(lanes, constrained))
    counted = std::min(counted, 2.0 * std::max(fit->first + fit->second * rows, cost.time / cost.weight));
  cost.weight = kDecay * cost.weight + 1.0;
  cost.rows = kDecay * cost.rows + rows;
  cost.rowsSquared = kDecay * cost.rowsSquared + double(rows) * rows;
  cost.time = kDecay * cost.time + counted;
  cost.rowsTime = kDecay * cost.rowsTime + rows * counted;
  cost.tokens = kDecay * cost.tokens + tokens;
}

} // namespace splash::model
