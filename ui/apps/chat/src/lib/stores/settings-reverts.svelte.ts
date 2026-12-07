/*
 * The settings fields commit as they are changed, so a change can be undone from the field
 * itself for a little while: this holds what each key was before its last commit, for how long
 * the field's Revert button stays on offer.
 */

import { SETTINGS_KEYS } from '#lib/constants/index.ts';

/** How long a field offers its Revert button after a commit. */
export const SETTINGS_REVERT_WINDOW_MS = 10_000;

export interface SettingsRevertEntry {
	/** The value the key held before the commit, undefined when the key was added. */
	previous: string | boolean | undefined;
	/** When the offer ends, in milliseconds since the epoch. */
	deadline: number;
}

const entries = $state(new Map<string, SettingsRevertEntry>());

let now = $state(Date.now());
let ticker: ReturnType<typeof setInterval> | undefined;

function stop(): void {
	if (ticker) {
		clearInterval(ticker);
		ticker = undefined;
	}
}

function tick(): void {
	now = Date.now();

	for (const [key, entry] of entries) {
		if (entry.deadline <= now) entries.delete(key);
	}

	if (entries.size === 0) stop();
}

export const settingsReverts = {
	/** Drops the offer on a key, as once its value is reverted. */
	clear(key: string): void {
		entries.delete(key);

		if (entries.size === 0) stop();
	},

	/** The offer on a key, or undefined when the field shows no Revert button. */
	entry(key: string): SettingsRevertEntry | undefined {
		return entries.get(key);
	},

	/** Holds what a key was before its commit, for the window a field offers its Revert. */
	record(key: string, previous: string | boolean | undefined): void {
		// the advanced switch is the form's own door, not a change to offer back
		if (key === SETTINGS_KEYS.SHOW_ADVANCED_SETTINGS) return;

		entries.set(key, { deadline: Date.now() + SETTINGS_REVERT_WINDOW_MS, previous });

		if (!ticker) ticker = setInterval(tick, 1000);
	},

	/** Whole seconds left on a key's offer, counting down. */
	secondsLeft(key: string): number {
		const entry = entries.get(key);

		if (!entry) return 0;

		return Math.max(0, Math.ceil((entry.deadline - now) / 1000));
	}
};
