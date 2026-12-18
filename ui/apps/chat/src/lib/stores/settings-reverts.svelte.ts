/*
 * The settings fields commit as they are changed, so a change can be undone from the field
 * itself for a little while: this holds what each key was before its first commit in the
 * window, for how long the field's Revert button stays on offer. A second commit inside the
 * window keeps the first one's value, so reverting gives way to what stood before any of them.
 * A switch shows no Revert: flipping it back undoes it.
 */

import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import { SvelteMap } from 'svelte/reactivity';

/** How long a field offers its Revert button after its first commit. */
const SETTINGS_REVERT_WINDOW_MS = 10_000;
/** How often the offers count down. */
const REVERT_TICK_MS = 1000;
/**
 * Keys that offer no Revert: the advanced switch is the form's own door, and the theme shows
 * its change at once, so it is changed back the way it was changed.
 */
const KEYS_WITHOUT_REVERT: readonly string[] = [
	SETTINGS_KEYS.SHOW_ADVANCED_SETTINGS,
	SETTINGS_KEYS.THEME
];

export interface SettingsRevertEntry {
	/** The value the key held before the window's first commit. */
	previous: string | boolean | undefined;
	/** When the offer ends, in milliseconds since the epoch. */
	deadline: number;
}

class SettingsRevertsStore {
	// a SvelteMap, so a field asking about a key that holds nothing yet tracks it: a plain state
	// map tracks neither an absent key's get nor the set that follows it
	#entries = new SvelteMap<string, SettingsRevertEntry>();
	#now = $state(Date.now());
	#ticker: ReturnType<typeof setInterval> | undefined;

	/** Drops the offer on a key, as once its value is reverted. */
	clear(key: string): void {
		this.#entries.delete(key);

		if (this.#entries.size === 0) this.#stop();
	}

	/** The offer on a key, or undefined when the field shows no Revert button. */
	entry(key: string): SettingsRevertEntry | undefined {
		return this.#entries.get(key);
	}

	/** The clock the offers count down against. */
	now(): number {
		return this.#now;
	}

	/** Holds what a key stood before the window's first commit, for the window's length. */
	record(key: string, previous: string | boolean | undefined): void {
		if (KEYS_WITHOUT_REVERT.includes(key)) return;

		const existing = this.#entries.get(key);

		// a second commit inside the window keeps the first one's value to go back to
		if (existing && existing.deadline > Date.now()) return;

		this.#entries.set(key, { deadline: Date.now() + SETTINGS_REVERT_WINDOW_MS, previous });

		if (!this.#ticker) this.#ticker = setInterval(() => this.#tick(), REVERT_TICK_MS);
	}

	/** Whole seconds left on a key's offer, counting down. */
	secondsLeft(key: string): number {
		const entry = this.#entries.get(key);

		if (!entry) return 0;

		return Math.max(0, Math.ceil((entry.deadline - this.#now) / 1000));
	}

	#stop(): void {
		if (this.#ticker) {
			clearInterval(this.#ticker);
			this.#ticker = undefined;
		}
	}

	#tick(): void {
		this.#now = Date.now();

		for (const [key, entry] of this.#entries) {
			if (entry.deadline <= this.#now) this.#entries.delete(key);
		}

		if (this.#entries.size === 0) this.#stop();
	}
}

export const settingsReverts = new SettingsRevertsStore();
