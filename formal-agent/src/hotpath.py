"""Slot-level deterministic scheduler: hard filters, requests, REQUIRED
deadlines, value-per-second ranking with marginal Jain coverage, and wait rule.

All scoring runs in O(candidates) scalar operations per slot.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

REQUEST_WEIGHTS = {"TOMORROW_NIGHT": 0.9, "ONE_WEEK": 0.5, "TWO_WEEKS": 0.32, "ONE_MONTH": 0.18}


def jain(counts: list[int]) -> float:
    total = sum(counts)
    if total == 0:
        return 0.0
    n = len(counts)
    return total * total / (n * sum(c * c for c in counts))


class HotPath:
    """Stateful selector; one instance per run."""

    def __init__(self, scenario, catalog: dict[str, dict[str, Any]]):
        self.sc = scenario
        self.catalog = catalog
        self.labels = sorted(scenario.region_ids)
        self.counts = {r: 0 for r in self.labels}      # completed tiles per region (all classes)
        self.base_estimate = 0.0                       # running base-science estimate for coverage pricing
        self.banked: dict[str, float] = {}             # tile -> banked score+bonus
        self.last_feasible: dict[str, str] = {}        # tile -> last night it was completable
        self.keep_regions: set[str] = set()            # LLM soft preference
        self.drop_tiles: set[str] = set()              # LLM+heuristic abandon list
        # Default quality floor and patience ratio for long surveys.
        self.quality_floor = 0.55
        self.patience_ratio = 0.85
        # Catch-up floor used only on large surveys when normal candidates miss.
        self.catchup_floor = 0.15
        # Gate catch-up ranking and waiver by survey scale so small surveys keep strict ranking.
        self.catchup = self.sc.tile_count >= 500
        self._night_slot_counts: dict[str, int] = {}   # cursor visits per night
        self._night_confirmed_midnight_shot: dict[str, bool] = {}  # a short shot finished mid-night
        self._pending_request: dict[str, str] = {}     # tile -> request_id still needing visits
        self._best_q: dict[str, float] = {}            # tile -> best quality seen so far
        self._last_preview: dict[str, float] = {}      # tile -> preview estimate of the last commit (anomaly watch)
        self._available_until: dict[str, str] = {}     # tile -> YYYYMMDD deadline from catalog
        self._shots: dict[tuple[str, str], int] = {}   # (tile, night) -> attempts this night
        self.tag_suspects: set[str] = set()            # in-band unreported tiles (from AnomalyWatch)

    def last_preview(self, tile_id: str) -> float:
        """Preview score of the tile's most recent committed exposure."""
        return self._last_preview.get(tile_id, 0.0)

    def _shot_count(self, tile_id: str, night: str) -> int:
        return self._shots.get((tile_id, night), 0)

    def _note_shot(self, tile_id: str, night: str) -> None:
        self._shots[(tile_id, night)] = self._shot_count(tile_id, night) + 1

    def load_deadlines(self, catalog: dict[str, dict[str, Any]]) -> None:
        """Read tile availability deadlines from the catalog rather than nightly windows."""
        for tile_id, row in catalog.items():
            self._available_until[tile_id] = str(row.get("available_until_utc", ""))[:10].replace("-", "")

    # ---- progress bookkeeping from each snapshot -------------------------
    def observe_progress(self, snapshot: dict[str, Any]) -> None:
        progress = snapshot.get("progress", {})
        done = set(progress.get("completed_tile_ids", []))
        self._last_done = done
        # Coverage evenness counts all completed tiles per region.
        self.counts = {r: 0 for r in self.labels}
        est = 0.0
        for tile_id in done:
            row = self.catalog.get(tile_id)
            if row:
                region = str(row.get("region_id", ""))
                if region in self.counts:
                    self.counts[region] += 1
                try:
                    est += 0.75 * float(row.get("tile_science_value", 0.0))
                except (TypeError, ValueError):
                    pass
        if est > 0:
            self.base_estimate = est
        last = snapshot.get("tile_last_finished") or {}
        last_id = str(last.get("tile_id") or "")
        try:
            realized = float(last.get("score") or 0.0)
        except (TypeError, ValueError):
            realized = 0.0
        if last_id and realized > 0:
            # Bank the public baseline of the last commit (efficiency-free),
            # so a later visit is only scheduled when quality actually improves.
            # Fall back to realized if we somehow lost the preview.
            public = self._last_preview.get(last_id, 0.0)
            self.banked[last_id] = max(self.banked.get(last_id, 0.0),
                                       public if public > 0 else realized)

    def hot_completed(self) -> set[str]:
        progress = getattr(self, "_last_done", None)
        return progress or set()

    # ---- scoring ----------------------------------------------------------
    def _quality(self, cand: dict[str, Any]) -> float:
        weather = cand.get("effective_weather", {})
        geo = cand.get("geometry", {})
        try:
            atmospheric = (float(weather["transparency"]) * float(weather["sky_quality"])
                           / (float(weather["seeing_arcsec"]) * float(geo["airmass"])))
        except (KeyError, TypeError, ZeroDivisionError):
            return -1.0
        return atmospheric * float(geo.get("lunar_quality_factor", 1.0))

    def _program(self, quality: float) -> str:
        if quality >= self.sc.dark_threshold:
            return "DARK"
        if quality >= self.sc.bright_threshold:
            return "BRIGHT"
        return "BACKUP"

    def _bonus(self, program: str) -> float:
        return {"DARK": 0.25, "BRIGHT": 0.15, "BACKUP": 0.08}[program]

    def _coverage_delta(self, region: str) -> float:
        """Positive marginal Jain coverage value of completing one more tile in `region`."""
        if self.sc.coverage_weight <= 0.0:
            return 0.0
        labels = self.labels
        counts = [float(self.counts[r]) for r in labels]
        total = sum(counts)
        if total <= 0:
            return 0.0
        n = len(counts)
        sum_sq = sum(c * c for c in counts)
        j = total * total / (n * sum_sq)
        i = labels.index(region)
        # Jain after +1 tile in `region`, minus Jain now; only the gain counts.
        new_sq = sum_sq + 2.0 * counts[i] + 1.0
        j_after = (total + 1.0) * (total + 1.0) / (n * new_sq)
        one_tile = self.sc.coverage_weight * self.base_estimate * (j_after - j)
        if one_tile <= 0.0:
            return 0.0  # floor negative marginal deltas at zero
        if not self.catchup:
            return one_tile
        # Scale catch-up bonus by relative deficit below the equal region share.
        m = min(counts)
        spread = max(counts) - m
        if spread <= 0:
            return one_tile
        share = total / n
        boost = 1.0 + min(3.0, max(0.0, share - counts[i]) / max(share, 1.0) * 3.0)
        return one_tile * boost

    def decide(self, snapshot: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, str]] | None]:
        self.observe_progress(snapshot)
        now_night = str(snapshot.get("cursor", {}).get("night_id", ""))
        # Adapt quality floor and patience ratio to remaining survey budget.
        nights_seen = len(self._night_slot_counts) or 1
        if self.sc.night_count:
            remaining_fraction = max(0.15, 1.0 - (nights_seen - 1) / max(1, self.sc.night_count))
        else:
            remaining_fraction = 1.0
        unfinished = max(0, self.sc.tile_count - len(self.hot_completed()))
        scarcity = unfinished / max(1.0, self.sc.tile_count * remaining_fraction)
        if self.sc.night_count <= 30:
            # Short surveys prioritize completion over waiting.
            self.quality_floor = 0.40
            self.patience_ratio = 0.70
        else:
            # Long surveys preserve higher quality standards.
            self.quality_floor = 0.55
            self.patience_ratio = 0.85
        offset = int(snapshot.get("cursor", {}).get("slot_offset_seconds", 0))
        self._night_slot_counts[now_night] = self._night_slot_counts.get(now_night, 0) + 1
        raw = [c for c in snapshot.get("candidate_tiles", [])
               if c.get("effective_weather", {}).get("is_observable")]
        now_iso = str(snapshot.get("cursor", {}).get("timestamp_utc", ""))
        candidates = [c for c in raw if self._fits_remaining(c, offset, now_night, now_iso)]
        # Keep REQUIRED tiles whose local window can finish even across slot boundaries.
        for c in raw:
            tile_id = str(c["tile_id"])
            if tile_id in self.sc.required_ids and c not in candidates \
                    and self._window_can_cover(c, now_iso):
                candidates.append(c)
        # Requested tiles with remaining visits bypass the completed-tile filter:
        # a visit on a completed tile is legal when it carries the request tag.
        for req in snapshot.get("active_requests", []):
            for r in req.get("tile_requirements", []):
                if int(r.get("remaining_visits", 0)) > 0:
                    tile_id = str(r["tile_id"])
                    for c in raw:
                        if str(c["tile_id"]) == tile_id and c not in candidates:
                            candidates.append(c)

        # 1. hard filters
        requested_now = set()
        for req in snapshot.get("active_requests", []):
            for r in req.get("tile_requirements", []):
                if int(r.get("remaining_visits", 0)) > 0:
                    requested_now.add(str(r["tile_id"]))
        pool = []
        for c in candidates:
            tile_id = str(c["tile_id"])
            done = bool(c.get("already_completed"))
            if tile_id in self.drop_tiles and not done:
                continue
            if done and not self.sc.mechanics and tile_id not in requested_now:
                continue
            pool.append(c)
        if not pool:
            return ({"action": "wait", "reason": "no observable candidate"}, None)

        # 2. due requests (expire soonest first; weight only breaks ties)
        due = []
        self._pending_request.clear()
        for req in snapshot.get("active_requests", []):
            remaining_nights = int(req.get("nights_remaining", 99)) if "nights_remaining" in req else None
            for r in req.get("tile_requirements", []):
                if int(r.get("remaining_visits", 0)) <= 0:
                    continue
                tile_id = str(r["tile_id"])
                match = [c for c in pool if str(c["tile_id"]) == tile_id]
                if match:
                    # Record which active request still needs this tile.
                    self._pending_request[tile_id] = str(req["request_id"])
                    due.append((
                        remaining_nights if remaining_nights is not None else 99,
                        int(req.get("required_tile_count", 1)),
                        tile_id,
                        match[0],
                    ))
        if due:
            due.sort(key=lambda item: item[0])
            c = due[0][3]
            # Wait for a DARK-band window when quality is below threshold and time permits.
            q_now = self._quality(c)
            if (not c.get("already_completed")) and q_now < self.sc.dark_threshold:
                try:
                    nights_left = self._window_left_nights(c, now_night)
                except ValueError:
                    nights_left = 99.0
                if nights_left > 3 and q_now < 0.85 * self._best_q.get(str(c["tile_id"]), q_now):
                    pass  # fall through to value ranking; request stays pending
                else:
                    return self._observe(c, snapshot, "due request")
            else:
                return self._observe(c, snapshot, "due request")

        # 3. REQUIRED tiles nearing either catalog expiry or tonight's visibility cutoff.
        def _closes_soon(c: dict[str, Any]) -> bool:
            try:
                now = datetime.fromisoformat(now_iso.replace("Z", "+00:00"))
                end = datetime.fromisoformat(str(c.get("window_end_utc", "")).replace("Z", "+00:00"))
                return 0.0 <= (end - now).total_seconds() <= 4500.0
            except (TypeError, ValueError):
                return False

        urgent = [c for c in pool
                  if str(c["tile_id"]) in self.sc.required_ids
                  and (self._window_left_nights(c, now_night) <= 3 or _closes_soon(c))
                  and self._quality(c) > 0.05
                  and self._shot_count(str(c["tile_id"]), now_night) < 2]
        if urgent:
            def _fits_window(c: dict[str, Any]) -> bool:
                try:
                    now = datetime.fromisoformat(now_iso.replace("Z", "+00:00"))
                    end = datetime.fromisoformat(str(c.get("window_end_utc", "")).replace("Z", "+00:00"))
                    return now + timedelta(seconds=float(c.get("nominal_exptime_seconds", 900))
                                           + (0.0 if str(c.get("scheduling_class")) == "REQUIRED" else 120.0)) <= end
                except (TypeError, ValueError):
                    return True
            c = max(urgent, key=lambda c: (_fits_window(c), self._quality(c)))
            self._note_shot(str(c["tile_id"]), now_night)
            # REQUIRED miss is -1000 vs interruption -100: a REQUIRED that can
            # only finish by crossing slots takes the crossing risk.
            decision, reports = self._observe(c, snapshot, "REQUIRED closing")
            if decision["action"] == "observe":
                exptime = float(c.get("nominal_exptime_seconds", 900))
                if exptime > 900 - offset:
                    self._night_confirmed_midnight_shot[now_night] = True
            return decision, reports

        # 3.5 Anomaly suspects: allow one follow-up visit when no fresh above-floor work waits.
        if self.tag_suspects and not any(
                not c.get("already_completed")
                and self._quality(c) >= self.quality_floor for c in pool):
            for c in pool:
                if str(c["tile_id"]) in self.tag_suspects \
                        and self._fits_remaining(c, offset, now_night, now_iso):
                    decision, reports = self._observe(c, snapshot, "anomaly suspect extra visit")
                    if decision["action"] == "observe":
                        exptime = float(c.get("nominal_exptime_seconds", 900))
                        if exptime > 900 - offset:
                            self._night_confirmed_midnight_shot[now_night] = True
                    return decision, reports

        # 4. Value-per-second ranking with marginal coverage bonus.
        # Catch-up below-floor shots only act as a twilight fallback when pass 1 is empty.
        best, best_score = None, 0.0
        waiver_best, waiver_score = None, 0.0
        for c in pool:
            tile_id = str(c["tile_id"])
            q = self._quality(c)
            if q < 0:
                continue
            # Patience filter: skip degraded quality when better windows were seen.
            seen = self._best_q.get(tile_id, 0.0)
            if q > seen:
                self._best_q[tile_id] = q
            waived = False
            if tile_id not in requested_now:
                # Allow lagging-region fallback in low-quality twilight slots on large surveys.
                waive = self.catchup and self._coverage_delta(str(c.get("region_id", ""))) > 0.0
                if q < (self.catchup_floor if waive else self.quality_floor):
                    continue
                if waive and q < self.quality_floor:
                    waived = True  # below-floor lagging shot: only a fallback
                elif not waive and seen > 0 and q < self.patience_ratio * seen:
                    continue
            program = self._program(q)
            gain = q * float(c.get("tile_science_value", 0.0)) * (1.0 + self._bonus(program))
            if self.sc.mechanics and c.get("already_completed"):
                gain -= self.banked.get(tile_id, 0.0)
                # Repeats need expected gain > 0. One extra visit is allowed for
                # an in-band unreported tile so the tag can span two nights.
                if gain <= 0 and tile_id not in self.tag_suspects:
                    continue
            if not c.get("already_completed"):
                gain += self._coverage_delta(str(c.get("region_id", "")))
            if self.keep_regions and str(c.get("region_id", "")) in self.keep_regions:
                gain *= 1.01  # soft tiebreak only
            per_second = gain / max(1.0, float(c.get("nominal_exptime_seconds", 900)))
            if waived:
                if per_second > waiver_score:
                    waiver_best, waiver_score = c, per_second
            elif per_second > best_score:
                best, best_score = c, per_second
        if best is None:
            best, best_score = waiver_best, waiver_score
        if best is None:
            return ({"action": "wait", "reason": "no positive-gain candidate"}, None)
        exptime = float(best.get("nominal_exptime_seconds", 900))
        if exptime <= 900 - offset:
            # A shot that finishes inside this slot proves the night has
            # capacity beyond the current cursor position.
            self._night_confirmed_midnight_shot[now_night] = True
        return self._observe(best, snapshot, "value/sec")

    def _preview_score(self, cand: dict[str, Any]) -> float:
        """Public baseline estimate for an exposure: value * quality * (1 + bonus)."""
        q = self._quality(cand)
        if q < 0:
            return 0.0
        program = self._program(q)
        value = float(cand.get("tile_science_value", 0.0))
        return q * value * (1.0 + self._bonus(program))

    def _observe(self, cand: dict[str, Any], snapshot: dict[str, Any], why: str):
        tile_id = str(cand["tile_id"])
        q = self._quality(cand)
        request_id = self._pending_request.get(tile_id, "")
        self._last_preview[tile_id] = self._preview_score(cand)
        decision = {
            "action": "observe",
            "tile_id": tile_id,
            "program": self._program(q),
            "request_id": request_id,
            "reason": f"{why} q={q:.3f}",
            "decision_source": "deterministic",
        }
        return decision, None

    def _fits_remaining(self, cand: dict[str, Any], offset: int, night_id: str,
                        now_iso: str = "") -> bool:
        """Check whether an exposure fits within window_end_utc and slot remainder."""
        try:
            exptime = float(cand.get("nominal_exptime_seconds", 900))
            altitude = float(cand.get("geometry", {}).get("altitude_deg", 90.0))
        except (TypeError, ValueError):
            return True
        if now_iso and str(cand.get("window_end_utc", "")):
            try:
                now = datetime.fromisoformat(now_iso.replace("Z", "+00:00"))
                end = datetime.fromisoformat(str(cand["window_end_utc"]).replace("Z", "+00:00"))
                # REQUIRED tiles use zero safety margin so tight visibility windows are not skipped.
                margin = 0.0 if str(cand.get("scheduling_class")) == "REQUIRED" else 120.0
                if now + timedelta(seconds=exptime + margin) > end:
                    return False
            except (TypeError, ValueError):
                pass
        remaining = 900 - offset
        if exptime <= remaining:
            return True
        # Allow cross-slot exposures only after a mid-night completion confirms remaining capacity.
        if offset == 0 and self._night_confirmed_midnight_shot.get(night_id):
            return altitude >= 40.0
        return False

    def _window_can_cover(self, cand: dict[str, Any], now_iso: str) -> bool:
        """True when the tile's own window can still cover a full exposure.
        Unknown window/timestamp counts as coverable (old behavior)."""
        if not now_iso or not str(cand.get("window_end_utc", "")):
            return True
        try:
            now = datetime.fromisoformat(now_iso.replace("Z", "+00:00"))
            end = datetime.fromisoformat(str(cand["window_end_utc"]).replace("Z", "+00:00"))
            return now + timedelta(seconds=float(cand.get("nominal_exptime_seconds", 900))
                                   + (0.0 if str(cand.get("scheduling_class")) == "REQUIRED" else 120.0)) <= end
        except (TypeError, ValueError):
            return True

    def _window_left_nights(self, cand: dict[str, Any], now_night: str) -> float:
        """Nights until the TILE's availability deadline (catalog, not nightly
        window): the candidate's window_end_utc resets every night."""
        try:
            night_num = int(now_night[1:9]) if len(now_night) >= 9 else 0
            tile_id = str(cand["tile_id"])
            deadline = self._available_until.get(tile_id, "")
            end_day = int(deadline) if deadline.isdigit() else 99991231
            return max(0.0, float(end_day - night_num))
        except (ValueError, IndexError):
            return 99.0
