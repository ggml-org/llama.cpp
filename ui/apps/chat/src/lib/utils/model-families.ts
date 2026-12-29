import { nameOf } from '#lib/utils/model-names.ts';

/** One family of a model list, and the entries it covers. */
export interface ModelFamilyGroup<T> {
	entries: T[];
	key: string;
	label: string;
}

/** Leading letters of a repo name, e.g. the `Qwen` of `Qwen3.8-27B`. */
const FAMILY_LETTERS = /^[A-Za-z]+/;
/** Separators between the segments of a repo name, e.g. the `Qwen3` of `Qwen3-8B`. */
const FAMILY_SEPARATORS = /[-_.]/;

/**
 * Family a repo belongs to: the leading letters of its name, so `Qwen3.5` and
 * `Qwen3.8-27B` both read as `Qwen`.
 */
export function modelFamilyKey(repo: string): string {
	const name = nameOf(repo);
	const letters = name.match(FAMILY_LETTERS);

	return letters ? letters[0] : name.split(FAMILY_SEPARATORS)[0] || name;
}

/** No model shares a family heading: the fallback of a list that is not grouped by family. */
export const NO_SHARED_FAMILY_MODELS: ReadonlySet<string> = new Set<string>();

/**
 * The entries standing under a family heading with at least one other entry. A family of one gets
 * no heading of its own - the row says all the heading would - so its model dresses for the
 * absence: its base org's avatar, and no org name unless the setting keeps them on at all times.
 */
export function modelsUnderSharedFamilies<T>(
	entries: T[],
	modelOf: (entry: T) => string,
	keyOf: (entry: T) => string
): Set<string> {
	const shared = new Set<string>();

	for (const family of groupModelFamilies(entries, modelOf)) {
		if (family.entries.length < 2) continue;

		for (const entry of family.entries) shared.add(keyOf(entry));
	}

	return shared;
}

/** Fold entries into families, so `Qwen` collects its sizes and variants. */
export function groupModelFamilies<T>(
	entries: T[],
	modelOf: (entry: T) => string
): ModelFamilyGroup<T>[] {
	const families = new Map<string, ModelFamilyGroup<T>>();

	for (const entry of entries) {
		const key = modelFamilyKey(modelOf(entry));
		const family = families.get(key);

		if (family) {
			family.entries.push(entry);

			continue;
		}

		families.set(key, { entries: [entry], key, label: key });
	}

	return Array.from(families.values());
}
