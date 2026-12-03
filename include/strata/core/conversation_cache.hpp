// CPU-only ownership and matching policy for --serve's parked conversations.
// Token equality, image identity, and steering mode are all required for reuse.
#pragma once

#include "strata/core/conversation_buffer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <utility>
#include <vector>

namespace strata::core {

struct ConversationImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ConversationImageKey&) const = default;
};

struct ConversationCheckpoint {
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    // the running state: ConversationBytes is std::vector<uint8_t> with the parked state's allocator (STRATA_CONV_MMAP,
    // conversation_alloc.hpp); the gdn recurrence alone is ~30 MB a stage
    ConversationBytes gdn, ple, tails, dead, block_pos;
    uint64_t used = 0; // upstream root-pinned/LRU checkpoint retention
    // STRATA_CKPT_VRAM_SLOTS: the tag of the device copy of `gdn` (0: none).  Set by conversation_checkpoint_save, the
    // only writer of a checkpoint's GDN bytes besides a whole copy (which keeps them equal, so it keeps the tag).
    uint64_t dev_tag = 0;
    // A shared-prefix pin (the request key pin=N): this checkpoint is the read-only prefix many suffix queries branch
    // from, so retention never evicts it (conv_cache.hpp) and a parked conversation holding it stays parked.  A run-time
    // mark only: it is not in the session file, a request that pins the same prefix again sets it.
    bool pinned = false;
    // STRATA_SLOT_PARK: the turn checkpoint a batch slot's conversation was parked with (its own, not one of the chain
    // it was admitted with).  Once that conversation goes on, the next slot image of it does not carry this one along
    // (it holds the new turn's).  A run-time mark only, not in the session file.
    bool slot_turn = false;
    // --prefill-pipe on a layer split: the plan a prompt segment [from, to) is read in - its chunk (0: none), the loan
    // its buffers were laid out for (which experts the prompt reads in place and which it streams: that sets bits
    // too), the pipe value it was planned with, whether it is one chunk and whether the plan changed the buffers'
    // chunks.  A periodic checkpoint taken inside such a segment keeps it, so a read that goes on from there reads the
    // rest in the same chunks with the same loan.  Run-time only, like `pinned` (a layer split saves no session files).
    struct PromptPlan {
        int64_t chunk = 0, from = -1, to = -1, lend = 0;
        double pipe = 0.0;
        bool single = false, chunked = false;
    } plan;
    // Ordinary layer-split checkpoints retain each device's running state.
    // Whole-session parking is currently single-GPU and rejects these parts.
    std::vector<ConversationCheckpoint> stage_parts;

    size_t bytes() const {
        size_t n = ids.capacity() * sizeof(int32_t) + imgs.capacity() * sizeof(ConversationImageKey) +
               gdn.capacity() + ple.capacity() + tails.capacity() + dead.capacity() + block_pos.capacity() +
               stage_parts.capacity() * sizeof(ConversationCheckpoint);
        for (const auto& part : stage_parts) n += part.bytes();
        return n;
    }
};

// Identity-layout K/V pages and completed indexer rows. For streamed layers the
// source is the authoritative host pool, NOT the replaceable VRAM slots.
struct ConversationKv {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    ConversationBuffer k, v, k_scale, v_scale, pooled;
    // STRATA_PARK_VRAM_MIB: the tag this layer's parts were recorded under in the park's VRAM slot (0: none).  Set by
    // conversation_kv_save; a restore that finds the slot copies from it instead of from the buffers above.
    uint64_t dev_tag = 0;
    // STRATA_PARK_VRAM_MIB: set while a background copy fills the buffers above from the slot; its deleter waits for
    // that copy and releases the slot.  This layer's own token (not shared): the layers outlive their image when they
    // are retained for the next park (ConversationCache::retain), and go in any order.  Last member: it goes before
    // any buffer.
    std::shared_ptr<void> pending;
    size_t bytes() const {
        return k.bytes() + v.bytes() + k_scale.bytes() + v_scale.bytes() + pooled.bytes();
    }
};

struct ConversationKvReuse {
    std::vector<ConversationKv> kv;
    // Original image extent for validation, and the earliest subsequent rewrite.
    int64_t captured_tokens = 0, unchanged_tokens = 0;
    // With a layer split: the later stages' own retained K/V, one per stage, same extents (empty: none)
    std::vector<ConversationKvReuse> stages;
    // The conversation the image was captured from (the first stage's only): a park reuses it only for the prefix it
    // shares with the conversation then in the main session (a batch slot may have replaced that session's K/V since).
    std::vector<int32_t> ids;
    size_t bytes() const {
        size_t n = kv.capacity() * sizeof(ConversationKv) + stages.capacity() * sizeof(ConversationKvReuse) +
                   ids.capacity() * sizeof(int32_t);
        for (const auto& layer : kv) n += layer.bytes();
        for (const auto& s : stages) n += s.bytes();
        return n;
    }
};

/// Layer-split parking: each running checkpoint holds the first stage's state and, in `stage_parts`, one part per
/// later stage; a parked conversation keeps them in one image per stage.  `split` MOVES the checkpoints apart (no
/// running state is copied): the complete ones (a part for each of `stages` stages) into `stage0` and `parts[k]`,
/// every part carrying the checkpoint's ids / images / LRU stamp, the others aside; `merge` puts them back in their
/// original order.  merge(split(x)) == x.
struct ConversationCheckpointSplit {
    std::vector<ConversationCheckpoint> stage0;
    std::vector<std::vector<ConversationCheckpoint>> parts;   ///< [stage][checkpoint]
    std::vector<ConversationCheckpoint> rest;                 ///< not split (no complete set of stage parts)
    std::vector<bool> complete;                               ///< per original position: in stage0/parts or in rest
};

inline ConversationCheckpointSplit conversation_checkpoints_split(std::vector<ConversationCheckpoint>&& checks,
                                                                  size_t stages) {
    ConversationCheckpointSplit out;
    out.parts.resize(stages);
    out.complete.reserve(checks.size());
    size_t whole = 0;
    for (const auto& c : checks) {
        const bool complete = c.stage_parts.size() == stages;
        out.complete.push_back(complete);
        whole += complete ? 1 : 0;
    }
    out.stage0.reserve(whole);
    out.rest.reserve(checks.size() - whole);
    for (auto& parts : out.parts) parts.reserve(whole);
    // Allocate and copy identity metadata before moving any running state.
    // If allocation fails, every input checkpoint remains usable by the caller.
    for (const auto& c : checks) {
        if (c.stage_parts.size() != stages) continue;
        for (size_t k = 0; k < stages; ++k) {
            ConversationCheckpoint part;
            part.ids = c.ids; part.imgs = c.imgs; part.used = c.used; part.pinned = c.pinned;
            part.slot_turn = c.slot_turn;
            out.parts[k].push_back(std::move(part));
        }
    }
    size_t w = 0;
    for (auto& c : checks) {
        if (c.stage_parts.size() != stages) { out.rest.push_back(std::move(c)); continue; }
        for (size_t k = 0; k < stages; ++k) {
            auto& dst = out.parts[k][w];
            auto& src = c.stage_parts[k];
            dst.gdn = std::move(src.gdn); dst.ple = std::move(src.ple);
            dst.tails = std::move(src.tails); dst.dead = std::move(src.dead);
            dst.block_pos = std::move(src.block_pos);
        }
        c.stage_parts.clear();
        out.stage0.push_back(std::move(c));
        ++w;
    }
    checks.clear();
    return out;
}

/// false (and `out` empty) when the parts do not line up: a stage with another number of checkpoints, or a part
/// whose ids differ from its checkpoint's.
inline bool conversation_checkpoints_merge(ConversationCheckpointSplit&& split, std::vector<ConversationCheckpoint>& out) {
    out.clear();
    for (const auto& p : split.parts)
        if (p.size() != split.stage0.size()) return false;
    size_t whole = 0, other = 0;
    for (bool c : split.complete) (c ? whole : other) += 1;
    if (!split.complete.empty() && (whole != split.stage0.size() || other != split.rest.size())) return false;
    if (split.complete.empty()) split.complete.assign(split.stage0.size(), true);   // a restored image: all whole
    for (size_t j = 0; j < split.stage0.size(); ++j)
        for (const auto& p : split.parts)
            if (p[j].ids != split.stage0[j].ids) return false;
    size_t w = 0, r = 0;
    for (bool c : split.complete) {
        if (!c) { out.push_back(std::move(split.rest[r++])); continue; }
        ConversationCheckpoint cp = std::move(split.stage0[w]);
        for (auto& p : split.parts) cp.stage_parts.push_back(std::move(p[w]));
        ++w;
        out.push_back(std::move(cp));
    }
    return true;
}

/// What conversation_checkpoints_split(checks, stages) puts in stage `k`'s list (0: `stage0`, k >= 1: `parts[k - 1]`),
/// COPIED, so `checks` stays as it is: a capture that runs beside the serve loop (STRATA_PARK_CAPTURE) reads the chain
/// while the loop may read it too.  Without a split (stages == 0) every checkpoint as it is.  `without_slot_turn`:
/// the ones marked slot_turn are left out (STRATA_SLOT_PARK: the chain a batch slot's image takes along).
/// `cancel` (STRATA_PARK_CKPT_CANCEL): looked at before each checkpoint of a split chain; once it is set the copy
/// stops, `*cancelled` says so and what was copied so far is returned (the caller drops it - a part of a chain is
/// never used).  Without a split the copy is not stopped.
inline std::vector<ConversationCheckpoint> conversation_checkpoints_stage_copy(
        const std::vector<ConversationCheckpoint>& checks, size_t stages, size_t k, bool without_slot_turn = false,
        const std::atomic<bool>* cancel = nullptr, bool* cancelled = nullptr) {
    std::vector<ConversationCheckpoint> out;
    if (cancelled) *cancelled = false;
    if (stages == 0) {
        if (!without_slot_turn) {
            out = checks;
            return out;
        }
        size_t n = 0;
        for (const auto& c : checks) n += c.slot_turn ? 0 : 1;
        out.reserve(n);
        for (const auto& c : checks)
            if (!c.slot_turn) out.push_back(c);
        return out;
    }
    if (k > stages) return out;
    size_t whole = 0;
    for (const auto& c : checks) whole += c.stage_parts.size() == stages && !(without_slot_turn && c.slot_turn) ? 1 : 0;
    out.reserve(whole);
    for (const auto& c : checks) {
        if (c.stage_parts.size() != stages || (without_slot_turn && c.slot_turn)) continue;
        if (cancel && cancel->load(std::memory_order_relaxed)) {
            if (cancelled) *cancelled = true;
            return out;
        }
        const ConversationCheckpoint& state = k == 0 ? c : c.stage_parts[k - 1];
        ConversationCheckpoint part;
        part.ids = c.ids; part.imgs = c.imgs; part.used = c.used; part.pinned = c.pinned; part.slot_turn = c.slot_turn;
        part.gdn = state.gdn; part.ple = state.ple; part.tails = state.tails; part.dead = state.dead;
        part.block_pos = state.block_pos;
        if (k == 0) {   // stage0 is the checkpoint itself in split: its prompt plan and VRAM copy tag too
            part.plan = c.plan;
            part.dev_tag = c.dev_tag;
        }
        out.push_back(std::move(part));
    }
    return out;
}

struct SavedConversation {
    // Runtime compatibility only; NOT a model/weights identity or disk schema.
    std::array<int64_t, 18> geometry{};
    // The session's layer carve the image was captured from ([0, n_layers) on one GPU); restore requires the same.
    int64_t layer_lo = 0, layer_hi = 0;
    ConversationCheckpoint live;
    std::vector<ConversationCheckpoint> checkpoints;
    std::vector<ConversationKv> kv; // main layers followed by the draft layer
    bool cvec = true;
    // with a layer split, the later stages' own images, one per stage, in stage order
    std::vector<SavedConversation> stage_images;
    /// The engine runs a drafter, but this image holds no draft-layer K/V: a batch slot's conversation
    /// (STRATA_SLOT_PARK; slots in pipelined groups draft nothing).  It is validated and restored without the draft
    /// layer, whose K/V below it then stays as it was - as after a slot's give-back: drafts may differ, tokens never.
    /// A run-time mark only, not in a session file.
    bool draftless = false;
    // STRATA_PARK_ASYNC: set while a background copy fills this image's K/V; its deleter waits for that copy, and as
    // one of the last members it runs before any buffer is freed (whichever copy of the image goes last)
    std::shared_ptr<void> pending;
    // STRATA_CKPT_ASYNC: the same for the background copy that fills `live.gdn` (the park's running state)
    std::shared_ptr<void> live_pending;

    /// Holds a pinned shared prefix (see ConversationCheckpoint::pinned): the parked-conversation budget keeps it.
    bool pinned() const {
        for (const auto& c : checkpoints) if (c.pinned) return true;
        return false;
    }

    size_t bytes() const {
        size_t n = live.bytes() + checkpoints.capacity() * sizeof(ConversationCheckpoint) +
                   kv.capacity() * sizeof(ConversationKv);
        for (const auto& s : stage_images) n += s.bytes();
        for (const auto& c : checkpoints) n += c.bytes();
        for (const auto& k : kv) n += k.bytes();
        return n;
    }
};

/// Every byte, id and mark of two checkpoints alike (stage parts too); vector capacities and VRAM copy tags aside.
inline bool conversation_checkpoint_same(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
    if (a.ids != b.ids || a.imgs != b.imgs || a.gdn != b.gdn || a.ple != b.ple || a.tails != b.tails ||
        a.dead != b.dead || a.block_pos != b.block_pos || a.used != b.used || a.pinned != b.pinned ||
        a.slot_turn != b.slot_turn ||
        a.stage_parts.size() != b.stage_parts.size()) return false;
    for (size_t i = 0; i < a.stage_parts.size(); ++i)
        if (!conversation_checkpoint_same(a.stage_parts[i], b.stage_parts[i])) return false;
    return true;
}
/// A dropped checkpoint made ready for reuse (STRATA_CKPT_POOL): its tokens, pictures, VRAM copy tag and every run-time
/// mark cleared (stage parts too), its running-state vectors kept for the next save to write into.  slot_turn is
/// cleared too: a recycled slot-turn checkpoint taken for a main-session save was otherwise left out of slot chains.
inline void conversation_checkpoint_clear_marks(ConversationCheckpoint& c) {
    c.ids.clear(); c.imgs.clear(); c.used = 0; c.pinned = false; c.dev_tag = 0; c.slot_turn = false;
    for (ConversationCheckpoint& part : c.stage_parts) conversation_checkpoint_clear_marks(part);
}
inline bool conversation_kv_same(const ConversationKv& a, const ConversationKv& b) {
    return a.format == b.format && a.cells == b.cells && a.heads == b.heads && a.head_dim == b.head_dim &&
           a.page_size == b.page_size && a.pooled_rows == b.pooled_rows && a.idx_dim == b.idx_dim &&
           a.k == b.k && a.v == b.v && a.k_scale == b.k_scale && a.v_scale == b.v_scale && a.pooled == b.pooled;
}
/// Two parked images alike in every byte (STRATA_PARK_CAPTURE_VERIFY: a capture against another of the same state).
inline bool conversation_image_same(const SavedConversation& a, const SavedConversation& b) {
    if (a.geometry != b.geometry || a.layer_lo != b.layer_lo || a.layer_hi != b.layer_hi || a.cvec != b.cvec ||
        a.draftless != b.draftless || !conversation_checkpoint_same(a.live, b.live) || a.checkpoints.size() != b.checkpoints.size() ||
        a.kv.size() != b.kv.size() || a.stage_images.size() != b.stage_images.size()) return false;
    for (size_t i = 0; i < a.checkpoints.size(); ++i)
        if (!conversation_checkpoint_same(a.checkpoints[i], b.checkpoints[i])) return false;
    for (size_t i = 0; i < a.kv.size(); ++i)
        if (!conversation_kv_same(a.kv[i], b.kv[i])) return false;
    for (size_t i = 0; i < a.stage_images.size(); ++i)
        if (!conversation_image_same(a.stage_images[i], b.stage_images[i])) return false;
    return true;
}

// STRATA_PARK_BORROW on a layer split: the checkpoints a borrower gets of the donor image `e`, copied (the donor
// keeps its own): the ones `keep` accepts (the caller's: at or below the resume point and on the prompt's path).
// With a layer split each comes with its stage parts, the same index of every stage image's chain (a restored image
// holds them index-aligned, as conversation_checkpoints_merge expects of a whole image), and they are merged into
// the checkpoint layout the session runs with.  False (and `out` empty): the stage chains do not line up, or a copy
// failed for memory - the caller then has no checkpoint and must not borrow: it takes the image instead (the take
// moves the checkpoints and allocates nothing), so the copy runs before the borrow/take branch is chosen.
template<class Keep>
bool conversation_borrow_checkpoints(const SavedConversation& e, Keep&& keep, std::vector<ConversationCheckpoint>& out) {
    out.clear();
    try {
        if (e.stage_images.empty()) {
            for (const auto& c : e.checkpoints)
                if (keep(c)) out.push_back(c);
            return true;
        }
        for (const auto& si : e.stage_images)
            if (si.checkpoints.size() != e.checkpoints.size()) return false;
        ConversationCheckpointSplit cs;
        cs.parts.resize(e.stage_images.size());
        for (size_t j = 0; j < e.checkpoints.size(); ++j) {
            if (!keep(e.checkpoints[j])) continue;
            cs.stage0.push_back(e.checkpoints[j]);
            for (size_t k = 0; k < e.stage_images.size(); ++k) cs.parts[k].push_back(e.stage_images[k].checkpoints[j]);
        }
        return conversation_checkpoints_merge(std::move(cs), out);
    } catch (const std::bad_alloc&) {
        out.clear();
        return false;
    }
}

/// `c` holds the state `ids` (with `images`) describes, or a continuation of it: its tokens start with `ids` and
/// its pictures below ids.size() are exactly `images`.  What an idle batch slot holds is then parked already (or
/// a longer continuation is), so the slot need not park it again before an admission overwrites it.
template<class Token>
bool conversation_covers(const ConversationCheckpoint& c, const std::vector<Token>& ids,
                         const std::vector<ConversationImageKey>& images) {
    const size_t n = ids.size();
    if (n == 0 || c.ids.size() < n) return false;
    for (size_t i = 0; i < n; ++i)
        if ((int64_t) c.ids[i] != (int64_t) ids[i]) return false;
    size_t j = 0;
    for (const auto& image : c.imgs) {
        if (image.start >= (int64_t) n) continue;
        if (j == images.size() || !(images[j++] == image)) return false;
    }
    return j == images.size();
}

template<class Token>
int64_t conversation_prefix(const ConversationCheckpoint& c, const std::vector<Token>& prompt,
                            const std::vector<ConversationImageKey>& images) {
    const size_t n = c.ids.size();
    // The last prompt token always starts the next verify window.
    if (n == 0 || n >= prompt.size() || !std::equal(c.ids.begin(), c.ids.end(), prompt.begin())) return 0;
    size_t j = 0;
    for (const auto& image : images) {
        if (image.start >= (int64_t) n) continue;
        if (j == c.imgs.size() || !(c.imgs[j++] == image)) return 0;
    }
    if (j != c.imgs.size()) return 0;
    return (int64_t) n;
}

class ConversationCache {
public:
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        bool live = false;
        uint64_t serial = 0;   // the entry's identity; its index shifts when entries before it go
    };

    ConversationCache(size_t budget, size_t slots, int64_t min_tokens = 0)
        : budget_(budget), slots_(slots), min_tokens_(min_tokens) {}
    bool enabled() const { return budget_ != 0 && slots_ != 0; }
    /// `--conversation-cache-min-tokens`: whether a conversation of this length is worth one of `slots`.  Every
    /// parked conversation costs a whole slot whatever its length, so a client that interleaves short side requests
    /// with one long conversation spends the cache on the side requests and evicts the long one (oldest first) -
    /// exactly the reuse it wanted.  0 parks every conversation, whatever its size.
    bool wants(int64_t tokens) const { return min_tokens_ <= 0 || tokens >= min_tokens_; }
    size_t bytes() const { return bytes_ + reuse_.bytes(); }
    size_t size() const { return entries_.size(); }
    size_t evictions() const { return evictions_; }
    // the longest parked conversation, in tokens (--kv-grow keeps the K/V that long while it could be restored)
    int64_t longest_tokens() const {
        int64_t n = 0;
        for (const auto& e : entries_) n = std::max<int64_t>(n, (int64_t) e.live.ids.size());
        return n;
    }

    // Retain only the restored K/V buffers, not duplicate running checkpoints.
    // This optimization never evicts a parked conversation to make itself fit.
    // `stage_kv`: with a layer split, the later stages' restored K/V (one per stage), retained with the first's.
    // `ids`: the conversation the K/V belongs to (take_reuse_for refuses it for any other; none: never reused).
    void retain(std::vector<ConversationKv>&& kv, int64_t tokens,
                std::vector<std::vector<ConversationKv>>&& stage_kv = {}, std::vector<int32_t> ids = {}) {
        reuse_ = {};
        ConversationKvReuse candidate{std::move(kv), tokens, tokens, {}, std::move(ids)};
        for (auto& k : stage_kv) candidate.stages.push_back(ConversationKvReuse{std::move(k), tokens, tokens, {}, {}});
        if (enabled() && candidate.bytes() <= budget_ - bytes_) reuse_ = std::move(candidate);
    }
    void limit_reuse(int64_t first_dirty) {
        reuse_.unchanged_tokens = std::min(reuse_.unchanged_tokens, first_dirty);
        for (auto& s : reuse_.stages) s.unchanged_tokens = std::min(s.unchanged_tokens, first_dirty);
        if (reuse_.unchanged_tokens <= 0) reuse_ = {};
    }
    ConversationKvReuse take_reuse() { return std::exchange(reuse_, {}); }
    /// Puts back what take_reuse() / take_reuse_for() returned when nothing used it (a capture that did not start):
    /// the same pages and extents, as if they had never been taken.
    void restore_reuse(ConversationKvReuse&& reuse) { reuse_ = std::move(reuse); }
    size_t budget() const { return budget_; }
    // The retained K/V for parking `live`: limited to the prefix `live` shares with the conversation it was captured
    // from, and nothing when they share none.  Without this a park after a batch slot gave its conversation back to the
    // main session wrote the RESTORED conversation's K/V into the new one's image (#1503, a cross-conversation leak).
    template<class Token>
    ConversationKvReuse take_reuse_for(const std::vector<Token>& live) {
        ConversationKvReuse r = std::exchange(reuse_, {});
        const int64_t n = std::min<int64_t>((int64_t) r.ids.size(), (int64_t) live.size());
        int64_t same = 0;
        while (same < n && (int64_t) r.ids[(size_t) same] == (int64_t) live[(size_t) same]) ++same;
        r.unchanged_tokens = std::min(r.unchanged_tokens, same);
        for (auto& st : r.stages) st.unchanged_tokens = std::min(st.unchanged_tokens, same);
        if (r.unchanged_tokens <= 0) return {};
        return r;
    }
    size_t retained_bytes() const { return reuse_.bytes(); }
    int64_t retained_tokens() const { return reuse_.kv.empty() ? 0 : reuse_.unchanged_tokens; }
    bool can_fit(size_t incoming, size_t held = 0) const {
        return enabled() && held <= budget_ && incoming <= budget_ - held &&
               entries_.size() < slots_ && bytes() <= budget_ - held - incoming;
    }

    template<class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) const {
        Match best;
        // Ties prefer the most recently parked branch. The caller prefers its
        // already-active state when that offers the same prefix length.
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
            if (e.cvec != cvec) continue;
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > best.tokens) best = {i, n, live, serials_[i]};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return best;
    }

    /// A parked conversation holds this state already (its live tokens or one of its checkpoints start with `ids`,
    /// same pictures, same steering): see conversation_covers.  Read-only; no LRU effect.
    template<class Token>
    bool holds(const std::vector<Token>& ids, const std::vector<ConversationImageKey>& images, bool cvec) const {
        for (const auto& e : entries_) {
            if (e.cvec != cvec) continue;
            if (conversation_covers(e.live, ids, images)) return true;
            for (const auto& c : e.checkpoints)
                if (conversation_covers(c, ids, images)) return true;
        }
        return false;
    }

    SavedConversation take(size_t index) {
        SavedConversation out = std::move(entries_.at(index));
        bytes_ -= out.bytes();
        erase(index);
        return out;
    }

    // A checkpoint inside a parked conversation that a NEW conversation starts with - a sibling subagent sharing the
    // system prompt and tool list, a compacted history - is borrowed: restored from the entry, which stays parked.
    // take() would move the whole conversation into the session and the new request would overwrite everything after
    // that checkpoint, so the other conversation's next turn would read its history again.  A match on the entry's
    // live state or on its deepest checkpoint is the same conversation going on (the deepest one: its client
    // re-rendered the last reply), whose tail is stale: that is still taken.  So is a match that reaches a pinned
    // shared prefix (pin=N): a borrow copies the checkpoints up to the match, and taking it instead keeps one
    // conversation holding the pin, as pin=N expects.
    // `shallow` (STRATA_PARK_BORROW=1): also less than half of the entry (2 * match < its live length), so the
    // conversation re-rendering a few dozen tokens before its end still takes - the deepest-checkpoint rule alone
    // would keep a stale copy behind every such turn.
    bool borrows(const Match& m, bool shallow = false) const {
        if (m.tokens <= 0 || m.live || m.index >= entries_.size() || serials_[m.index] != m.serial) return false;
        if (shallow && 2 * (uint64_t) m.tokens >= (uint64_t) entries_[m.index].live.ids.size()) return false;
        size_t deepest = 0;
        for (const auto& c : entries_[m.index].checkpoints) {
            if (c.pinned && (int64_t) c.ids.size() <= m.tokens) return false;
            deepest = std::max(deepest, c.ids.size());
        }
        return (size_t) m.tokens < deepest;
    }
    // The entry with this identity: its index (SIZE_MAX: gone), or the entry itself (nullptr: gone; the pointer is
    // valid until the cache changes).
    size_t index_of(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (serials_[i] == serial) return i;
        return SIZE_MAX;
    }
    const SavedConversation* find(uint64_t serial) const {
        const size_t i = index_of(serial);
        return i == SIZE_MAX ? nullptr : &entries_[i];
    }
    // While a borrowed entry (the donor) is being restored, parking the outgoing conversation must not evict or drop
    // it: guard() it.  When the outgoing image fits only without it, make_room refuses before evicting anything and
    // guard_blocked() says so: the caller then takes the entry as before, so the conversation that was active a
    // moment ago keeps its place.
    void guard(uint64_t serial) { guarded_ = serial; guard_blocked_ = false; }
    void unguard() { guarded_ = 0; }
    bool guard_blocked() const { return guard_blocked_; }
    size_t borrowed() const { return borrowed_; }
    void count_borrow() { ++borrowed_; }

    // STRATA_PARK_BORROW on a layer split: there a borrow takes the entry (take(), so the outgoing park counts it as
    // held and can neither evict nor supersede it), restores it whole, copies the checkpoints it needs and puts it
    // back here, at the LRU place its identity `serial` names (the Match's; 0: never parked, the young end).  Nothing
    // is allocated.  What would have happened to it had it stayed parked happens now: an entry parked after it that
    // supersedes it (the same conversation went on elsewhere while it was out) drops it, and the slot count and
    // budget hold as for put(), the oldest entry going first - which may be this one.  The retained K/V goes (the
    // restore described this image, not the session).  True: parked again; false: superseded, evicted or too big
    // (freed, or the eviction sink has it).
    bool put_back(SavedConversation&& image, uint64_t serial) {
        const size_t n = image.bytes();
        reuse_ = {};
        if (!enabled() || n > budget_) return false;
        if (serial == 0 || serial >= next_serial_) serial = next_serial_++;
        {
            // drop_superseded's own rules, run by each later entry against this image alone
            std::deque<SavedConversation> rest = std::exchange(entries_, {});
            std::deque<uint64_t> rest_serials = std::exchange(serials_, {});
            const size_t rest_bytes = std::exchange(bytes_, n);
            const uint64_t rest_guard = std::exchange(guarded_, 0);
            entries_.push_back(std::move(image));
            serials_.push_back(serial);
            bool superseded = false;
            for (size_t i = 0; i < rest.size() && !superseded; ++i)
                superseded = rest_serials[i] > serial &&
                             drop_superseded(rest[i].live.ids, rest[i].live.imgs, rest[i].checkpoints, rest[i].cvec) > 0;
            if (!superseded) image = std::move(entries_.front());
            entries_ = std::move(rest);
            serials_ = std::move(rest_serials);
            bytes_ = rest_bytes;
            guarded_ = rest_guard;
            if (superseded) return false;
        }
        size_t at = 0;
        while (at < serials_.size() && serials_[at] < serial) ++at;
        entries_.insert(entries_.begin() + (std::ptrdiff_t) at, std::move(image));
        serials_.insert(serials_.begin() + (std::ptrdiff_t) at, serial);
        bytes_ += n;
        while (entries_.size() > slots_ || bytes_ > budget_) {
            if (!evict_oldest(true)) {
                // only pinned ones are left beside it: it goes (before it came back, everything else fit)
                if (const size_t i = index_of(serial); i != SIZE_MAX) {
                    bytes_ -= entries_[i].bytes();
                    erase(i);
                }
                return false;
            }
            if (index_of(serial) == SIZE_MAX) return false;
        }
        ++put_back_;
        return true;
    }
    size_t put_backs() const { return put_back_; }   // the images put_back() parked again

    // Reserve before allocating a snapshot. held is an incoming image removed
    // with take() but still alive during the exchange; count it against RAM too.
    bool make_room(size_t incoming, size_t held = 0) {
        if (!enabled() || held > budget_ || incoming > budget_ - held) return false;
        auto stays = [&](size_t i) { return entries_[i].pinned() || (guarded_ != 0 && serials_[i] == guarded_); };
        if (guarded_ != 0 && index_of(guarded_) != SIZE_MAX) {
            // with everything else gone, would it fit beside the entries that stay (the guarded donor and any pinned
            // shared prefix)?  If not, evict nothing
            size_t kept = 0, kept_bytes = 0;
            for (size_t i = 0; i < entries_.size(); ++i)
                if (stays(i)) { ++kept; kept_bytes += entries_[i].bytes(); }
            if (kept >= slots_ || kept_bytes > budget_ - held - incoming) { guard_blocked_ = true; return false; }
        }
        if (bytes() > budget_ - held - incoming) reuse_ = {};
        while (!entries_.empty() && (entries_.size() >= slots_ || bytes_ > budget_ - held - incoming)) {
            // the oldest entry that does not hold a pinned shared prefix leaves; with only pinned ones left the new
            // image does not fit (the caller skips parking it - the pinned prefix is what the queries come back to)
            if (!evict_oldest(true)) return false;
        }
        return true;
    }

    // The parked conversation that has gone unused the longest.  This is make_room()'s loop body, so
    // the parking path can also free RAM one entry at a time on demand (see the physical-RAM admission
    // gate in generate.cpp).  A ConversationBuffer is a list of segments of up to 16 MiB, each its own
    // allocation, and a checkpoint's running state is a few vectors of up to ~30 MB.  Freeing them does NOT
    // by itself give the memory back to the kernel (#3115, conversation_alloc.hpp): glibc serves any request
    // from a free arena chunk before it looks at its mmap threshold, so once the arenas hold freed snapshots
    // the 16 MiB segments are carved from them too (with the default dynamic threshold they are anyway, after
    // the first free), and a thread arena keeps the freed chunks resident.  The RSS - and the MemAvailable /
    // cgroup reading the physical-RAM gate takes next - then stays where it was.  With STRATA_CONV_MMAP=1
    // every such allocation of at least 64 KiB is its own mapping, munmap'ed here, and the memory is back with
    // the kernel when this returns; the small rest (under 64 KiB a buffer) stays with malloc.
    // False when none can go (empty, or only entries that hold a pinned shared prefix are left).
    // `spill` (make_room's evictions: the cache made room for another image): an eviction sink may keep the image
    // (STRATA_CONV_TIER_DIR, conversation_tier.hpp).  The physical-RAM gate and a save's reclaim evict to get the memory
    // back, so their victims are freed here at once - the sink only hears of them.
    bool evict_oldest(bool spill = false) {
        // the oldest entry that holds no pinned shared prefix and is not the guarded (borrowed) donor
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].pinned() || (guarded_ != 0 && serials_[i] == guarded_)) continue;
            bytes_ -= entries_[i].bytes();
            ++evictions_;
            if (!evict_sink_) {
                erase(i);
                return true;
            }
            SavedConversation image = std::move(entries_[i]);
            erase(i);
            evict_sink_(std::move(image), spill);
            return true;   // (whatever the sink left of `image` is freed here)
        }
        return false;
    }
    // STRATA_GATE_EVICT (conversation_memory.hpp, gate_evict_to_fit): what the physical-RAM gates could get back.
    // The accounted bytes of every entry evict_oldest() may take (all but the pinned ones and the guarded donor), and
    // of the one it takes next (nullopt: none can go).
    size_t evictable_bytes() const {
        size_t n = 0;
        for (size_t i = 0; i < entries_.size(); ++i)
            if (!entries_[i].pinned() && !(guarded_ != 0 && serials_[i] == guarded_)) n += entries_[i].bytes();
        return n;
    }
    std::optional<size_t> oldest_evictable_bytes() const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (!entries_[i].pinned() && !(guarded_ != 0 && serials_[i] == guarded_)) return entries_[i].bytes();
        return std::nullopt;
    }
    /// Where evicted images go (none: freed).  Never drop_superseded's or clear()'s: those are not wanted any more.
    using EvictSink = std::function<void(SavedConversation&&, bool spill)>;
    void set_evict_sink(EvictSink sink) { evict_sink_ = std::move(sink); }

    // #879: every parked conversation (pinned ones too) and the retained K/V go - after non-finite logits any of them
    // may carry the poison.  Returns how many were parked.
    size_t clear() {
        const size_t n = entries_.size();
        entries_.clear();
        serials_.clear();
        bytes_ = 0;
        reuse_ = {};
        return n;
    }

    // The slot count, so a caller that evicts in a loop has a bound it did not invent.
    size_t slots() const { return slots_; }

    // #342: drop the parked entries an outgoing conversation (its live tokens and checkpoint chain) supersedes:
    // the same conversation a turn back, whose DEEPEST checkpoint the outgoing chain still holds, so all it adds
    // is the tail the client rewrote (the reply as it was generated, before the next request re-rendered it) and
    // checkpoints older than that one.  A subagent's successive turns parked one such copy each, and make_room's
    // oldest-first eviction then pushed the parent conversation out after `slots` turns.  An entry without
    // checkpoints, or whose deepest checkpoint the outgoing chain does not hold (another conversation that only
    // shares the system prompt's root with it), is kept.  Returns how many were dropped.
    //
    // set_supersede_prefix(true) (STRATA_SUPERSEDE_PREFIX, implied by STRATA_SLOT_PARK) decides by tokens instead.
    // With STRATA_SLOT_CKPT_MOVE a turn checkpoint moves into its batch slot, so a parked chain often holds only the
    // system prompt's root, and the rule above then drops every other conversation that shares that root; a batch
    // slot's image (STRATA_SLOT_PARK) holds only its turn checkpoint, so the chain rule never finds its predecessor.
    // By prefix, an entry that holds no pinned prefix is superseded when its live tokens start the outgoing ones
    // (this conversation, earlier), or when its deepest checkpoint starts them and is longer than the outgoing chain's
    // shallowest checkpoint (deeper than any root the two may share).  A root alone never drops an entry.  The
    // guarded donor stays either way.
    void set_supersede_prefix(bool on) { supersede_prefix_ = on; }
    bool supersede_prefix() const { return supersede_prefix_; }
    size_t drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) {
        if (supersede_prefix_) return drop_superseded_by_prefix(ids, images, checkpoints, cvec);
        auto held = [&](const ConversationCheckpoint& c) {
            if (c.ids == ids && c.imgs == images) return true;
            for (const auto& k : checkpoints)
                if (k.ids == c.ids && k.imgs == c.imgs) return true;
            return false;
        };
        size_t dropped = 0;
        for (size_t i = 0; i < entries_.size();) {
            const auto& e = entries_[i];
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
            if (e.cvec == cvec && deepest && !deepest->ids.empty() && held(*deepest) &&
                !(guarded_ != 0 && serials_[i] == guarded_)) {
                bytes_ -= e.bytes();
                erase(i);
                ++dropped;
                continue;
            }
            ++i;
        }
        superseded_ += dropped;
        return dropped;
    }
    // A batch slot's chain holds one checkpoint (the one its admission copied in), while the main session's parked copy of the same
    // conversation keeps the whole chain - the root checkpoint at the end of an agent's system prompt and tools among them, the one its
    // next conversations borrow (borrows()).  Parking the slot (#2526) would drop that copy as superseded (#342: the slot's chain holds its
    // deepest checkpoint) and the root with it: every sibling then reads the shared prefix again (#4420, 0.2.6 -> 0.2.7: 323 ms -> 4130 ms
    // for a 5 K-token prefix).  True when drop_superseded(ids, images, checkpoints, cvec) would drop an entry that has a checkpoint the
    // given chain does not hold.  Nothing is changed.  With set_supersede_prefix: the entries the prefix rule would
    // drop, and a checkpoint marked slot_turn does not count (a slot image's turn checkpoint, which the next image of
    // that conversation leaves behind on purpose: STRATA_SLOT_PARK).
    bool supersedes_richer(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) const {
        if (supersede_prefix_) {
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (!superseded_by_prefix(i, ids, images, checkpoints, cvec)) continue;
                for (const auto& c : entries_[i].checkpoints) {
                    if (c.slot_turn) continue;
                    bool held = c.ids == ids && c.imgs == images;
                    for (const auto& k : checkpoints) held = held || (k.ids == c.ids && k.imgs == c.imgs);
                    if (!held) return true;
                }
            }
            return false;
        }
        auto held = [&](const ConversationCheckpoint& c) {
            if (c.ids == ids && c.imgs == images) return true;
            for (const auto& k : checkpoints)
                if (k.ids == c.ids && k.imgs == c.imgs) return true;
            return false;
        };
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
            if (e.cvec != cvec || !deepest || deepest->ids.empty() || !held(*deepest) ||
                (guarded_ != 0 && serials_[i] == guarded_))
                continue;
            for (const auto& c : e.checkpoints)
                if (!held(c)) return true;
        }
        return false;
    }
    size_t superseded() const { return superseded_; }
    size_t drop_superseded_by_prefix(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                                     const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) {
        size_t dropped = 0;
        for (size_t i = 0; i < entries_.size();) {
            if (superseded_by_prefix(i, ids, images, checkpoints, cvec)) {
                bytes_ -= entries_[i].bytes();
                erase(i);
                ++dropped;
                continue;
            }
            ++i;
        }
        superseded_ += dropped;
        return dropped;
    }
    /// --conversation-cache-park-gain N: the longest parked entry this conversation's outgoing state supersedes, in
    /// tokens, 0 when it has none.  It is the entry drop_superseded() would remove, so the caller can tell whether a
    /// park now would only rewrite what a turn from now drops: the prefix such an entry holds is this conversation's
    /// prefix, and the conversation only appends, so the copy stays usable for the reuse it was made for.
    size_t parked_prefix_tokens(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                                const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) const {
        size_t longest = 0;
        for (const auto& e : entries_) {
            if (e.cvec != cvec) continue;
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
            if (!deepest || deepest->ids.empty()) continue;
            bool holds = deepest->ids == ids && deepest->imgs == images;
            for (const auto& k : checkpoints)
                if (!holds && k.ids == deepest->ids && k.imgs == deepest->imgs) holds = true;
            if (holds) longest = std::max(longest, deepest->ids.size());
        }
        return longest;
    }

    bool put(SavedConversation&& image, size_t held = 0) {
        const size_t n = image.bytes();
        if (!enabled() || held > budget_ || n > budget_ - held) return false;   // make_room's refusal, first
        drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec);
        if (!make_room(n, held)) return false;
        entries_.push_back(std::move(image));
        serials_.push_back(next_serial_++);
        bytes_ += n;
        return true;
    }

private:
    // set_supersede_prefix's rule for entry i (drop_superseded_by_prefix, supersedes_richer)
    bool superseded_by_prefix(size_t i, const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                              const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) const {
        // c's tokens, and the pictures among them, start the outgoing conversation
        auto starts = [&](const ConversationCheckpoint& c) {
            const size_t n = c.ids.size();
            if (n == 0 || n > ids.size() || !std::equal(c.ids.begin(), c.ids.end(), ids.begin())) return false;
            size_t j = 0;
            for (const auto& image : images) {
                if (image.start >= (int64_t) n) continue;
                if (j == c.imgs.size() || !(c.imgs[j++] == image)) return false;
            }
            return j == c.imgs.size();
        };
        size_t root = 0;   // the outgoing chain's shallowest checkpoint (0: none - then only the live rule applies)
        for (const auto& k : checkpoints)
            if (!k.ids.empty() && (root == 0 || k.ids.size() < root)) root = k.ids.size();
        const auto& e = entries_[i];
        const ConversationCheckpoint* deepest = nullptr;
        for (const auto& c : e.checkpoints)
            if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
        const bool earlier = starts(e.live) || (deepest && root > 0 && deepest->ids.size() > root && starts(*deepest));
        return e.cvec == cvec && !e.pinned() && earlier && !(guarded_ != 0 && serials_[i] == guarded_);
    }
    void erase(size_t index) {
        entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
        serials_.erase(serials_.begin() + (std::ptrdiff_t) index);
    }
    size_t budget_ = 0, slots_ = 0, bytes_ = 0, evictions_ = 0, superseded_ = 0, borrowed_ = 0, put_back_ = 0;
    int64_t min_tokens_ = 0;   // --conversation-cache-min-tokens: 0 parks every conversation, whatever its size
    std::deque<SavedConversation> entries_; // least recently active first
    std::deque<uint64_t> serials_;          // entries_[i]'s identity, never reused
    uint64_t next_serial_ = 1, guarded_ = 0;
    bool guard_blocked_ = false;
    bool supersede_prefix_ = false;   // drop_superseded by tokens (set_supersede_prefix)
    EvictSink evict_sink_;            // set_evict_sink
    ConversationKvReuse reuse_;
};

} // namespace strata::core
